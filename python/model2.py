# The model that respects a global turn. It is built beside model.py and will replace it.

from math import log
import torch
from torch import nn, Tensor
from observe import Archive
from memory2 import Bag
from equivariance import Bundle, EquivariantBlock, EquivariantPool, Gate, Mix
from equivariance import add, concat, get_invariants, pack, split
from config import *

# The read function converts a batch of tokens into a bundle and a mask.
# The mask is true for a hidden token. A token without a seen flag is never hidden.
def read(tokens: Tensor, scalar_count: int, flagged: bool = True) -> tuple[Bundle, Tensor]:
    body = tokens[..., :-1] if flagged else tokens # everything but the seen flag
    hidden = tokens[..., -1] < 0.5 if flagged else torch.zeros(tokens.shape[:-1], dtype=torch.bool)
    return split(body, scalar_count), hidden

time_pairs = window_width // 2 # pairs of a query or key that turn with time: the waves that fit a full bag
still_pairs = 10 # pairs that do not turn, for matching on content alone
way_count = 8 # vectors of a query or key, for matching on direction
bump_count = 8 # smooth bumps over distance, for matching on how far away a memory was made
bump_scale = 25.0 # the distance below which the bumps are evenly spaced; beyond it their spacing grows with distance
bump_limit = log(1 + 2 * world_radius_max / bump_scale) # the squashed distance across the largest world
bump_step = bump_limit / (bump_count - 1) # between neighbouring bumps, and the width of each
bump_centers = torch.arange(bump_count) * bump_step # (bump_count,), in squashed distance
time_waves = 2 * torch.pi * torch.arange(1, time_pairs + 1) / window_width # (time_pairs,), radians per slot of time

# Input: a distance in world units, (..., 1)
# Output: the height of each bump at that distance, (..., bump_count), each between 0 and 1
def get_bumps(distance: Tensor) -> Tensor:
    squashed = torch.log1p(distance / bump_scale) # even steps here are growing steps in distance
    return torch.exp(-0.5 * ((squashed - bump_centers) / bump_step) ** 2)

class Recall(nn.Module): # attention over a bag of memories
    def __init__(self, scalar_count: int, vector_count: int, heads: int, stride: int): # stride: steps between memories
        super().__init__()
        self.heads, self.stride = heads, stride
        self.key_size = 2 * (time_pairs + still_pairs) # the pairs that turn with time, then the rest
        query_size = self.key_size + bump_count # a query also says how far away it would like a memory to be
        scale = self.key_size ** -0.5
        self.base = nn.Parameter(scale * torch.randn(heads, query_size)) # the query before the present adds to it
        self.ask = nn.Linear(scalar_count, heads * query_size) # what the present's scalars add to the query
        self.ask_way = Mix(vector_count, heads * way_count) # the query's vectors, from the present's vectors
        self.key = nn.Linear(scalar_count, self.key_size) # what each memory is matched by, shared by the heads
        self.key_way = Mix(vector_count, way_count) # the key's vectors, from the memory's vectors
        self.offset_way = Gate(bump_count, way_count) # how the direction to a memory enters each of the key's vectors
        self.blank = nn.Parameter(scale * torch.randn(self.key_size)) # the key of "no memory"
        self.out = nn.Linear(heads * (scalar_count + 1), scalar_count) # reads each head's pooled scalars and age
        self.out_way = Mix(heads * (vector_count + 1), vector_count) # reads each head's pooled vectors and offset
        for layer in (self.ask, self.out): # the present starts with no say in the query, and the result at zero
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        for mix in (self.ask_way, self.out_way): # a query has no vectors of its own, so that part starts silent
            nn.init.zeros_(mix.weight)
    # Inputs:
    #   present: the present summary, from which the query is made: (batch, scalar_count) and (batch, vector_count)
    #   memories: a bag of memories, each a past summary tagged with where and when it was made, (batch, width, ...)
    #   position: (batch, 2), where the bot is at present. It is absolute, but only differences are used.
    #   time: (batch, 1), The present time. Only differences are used.
    # Output: a bundle of (batch, scalar_count) and (batch, vector_count)
    def forward(self, present: Bundle, memories: Bag, position: Tensor, time: Tensor) -> Bundle:
        batch, width = memories.hidden.shape
        summaries = Bundle(memories.scalars, memories.vectors) # the content of each memory, without its tags
        offset = memories.position - position[:, None, :] # (batch, width, 2), to where each memory was made, a vector
        distance = offset.norm(dim=-1, keepdim=True) # (batch, width, 1), a scalar
        slots = (time[:, None, :] - memories.time) / (self.stride * time_step) # (batch, width, 1), memories ago
        bumps = get_bumps(distance) # (batch, width, bump_count)
        offset = torch.complex(offset[..., 0], offset[..., 1]) / view_radius # (batch, width), complex
        direction = offset / offset.abs().clamp(min=1e-6) # (batch, width), a unit complex number, or zero

        query = self.base + self.ask(present.scalars).view(batch, self.heads, -1) # (batch, heads, query_size)
        query_key, query_far = query[..., :self.key_size], query[..., self.key_size:] # the last part is for the bumps
        query_way = self.ask_way(present.vectors).view(batch, self.heads, way_count) # (batch, heads, way_count)

        keys = self.key(summaries.scalars) # (batch, width, key_size)
        turning = keys[..., :2 * time_pairs].unflatten(-1, (time_pairs, 2)) # (batch, width, time_pairs, 2)
        turning = torch.complex(turning[..., 0], turning[..., 1]) # each pair read as one complex number
        angle = slots * time_waves # (batch, width, time_pairs), each wave's angle for the time since the memory
        turning = turning * torch.polar(torch.ones_like(angle), angle) # only differences in time enter
        keys = torch.cat([torch.view_as_real(turning).flatten(start_dim=-2), keys[..., 2 * time_pairs:]], dim=-1)
        toward = direction[..., None] * self.offset_way(bumps) # (batch, width, way_count), the direction to each memory
        keys_way = self.key_way(summaries.vectors) + toward # (batch, width, way_count)

        match = keys @ query_key.transpose(1, 2) # (batch, width, heads), on content and on time
        far = bumps @ query_far.transpose(1, 2) # (batch, width, heads), on how far away the memory was made
        way = (keys_way.conj() @ query_way.transpose(1, 2)).real # (batch, width, heads), on which way: turns cancel
        hidden = memories.hidden[:, :, None] # (batch, width, 1)
        scores = (match + far + way).masked_fill(hidden, float('-inf')) # hidden memories get no weight
        blank = (query_key @ self.blank)[:, None, :] # (batch, 1, heads)
        weights = (torch.cat([scores, blank], dim=1) / self.key_size ** 0.5).softmax(dim=1)[:, :width]
        weights = weights.transpose(1, 2) # (batch, heads, width), summing to less than 1 over the memories

        age = slots / width # (batch, width, 1), 1 after a full bag
        scalars = weights @ torch.cat([summaries.scalars, age], dim=-1) # (batch, heads, scalar_count + 1)
        vectors = torch.cat([summaries.vectors, offset[..., None]], dim=-1) # (batch, width, vector_count + 1)
        vectors = weights.to(vectors.dtype) @ vectors # (batch, heads, vector_count + 1), with real weights
        return Bundle(self.out(scalars.flatten(start_dim=1)), self.out_way(vectors.flatten(start_dim=1)))

thrusts = torch.complex(action_tensor[1:, 0], action_tensor[1:, 1]) # (actions - 1,), each a unit complex number
assert not action_tensor[0].any() # the first action is to stop, and every other is a thrust

def get_head(size_in: int, size_out: int, hidden_size: int, quiet: bool = False) -> nn.Sequential: # an ordinary network
    last = nn.Linear(hidden_size, size_out)
    if quiet: # the head gives zero until training says otherwise
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    first, middle = nn.Linear(size_in, hidden_size), nn.Linear(hidden_size, hidden_size)
    return nn.Sequential(first, nn.SiLU(), middle, nn.SiLU(), last)

class InvariantHead(nn.Module): # numbers that a global turn leaves alone, from a bundle
    def __init__(self, scalar_count: int, vector_count: int, narrow_count: int, size_out: int, quiet: bool = False):
        super().__init__()
        self.narrow = Mix(vector_count, narrow_count) # the vectors that are compared in pairs
        self.net = get_head(scalar_count + narrow_count ** 2, size_out, scalar_count + 2 * vector_count, quiet)
    def forward(self, bundle: Bundle) -> Tensor: # (batch, size_out)
        invariants = get_invariants(self.narrow(bundle.vectors)) # (batch, narrow_count ** 2)
        return self.net(torch.cat([bundle.scalars, invariants], dim=-1))

class ThrustHead(nn.Module): # one number for each thrust, which follows a global turn from one thrust to the next
    def __init__(self, scalar_count: int, vector_count: int):
        super().__init__()
        size = scalar_count + 2 * vector_count # the scalars, then each vector's parts along the thrust and to its left
        self.net = get_head(size, 1, size, quiet=True) # one network, shared by every thrust
    def forward(self, bundle: Bundle) -> Tensor: # (batch, actions - 1)
        along = bundle.vectors[:, None, :] * thrusts.conj()[:, None] # (batch, actions - 1, vector_count), complex
        scalars = bundle.scalars[:, None, :].expand(-1, along.shape[1], -1) # (batch, actions - 1, scalar_count)
        return self.net(torch.cat([scalars, along.real, along.imag], dim=-1)).squeeze(-1)

class Bot(nn.Module):
    def __init__(self, scalar_count: int = 32, vector_count: int = 16, heads: int = 4, narrow_count: int = 4):
        super().__init__()
        counts = (scalar_count, vector_count, narrow_count) # what every block gives, and how many vectors it compares
        observer_vector_count = (observer_token_size - observer_scalar_count) // 2
        star_vector_count = (star_token_size - 1 - star_scalar_count) // 2 # the seen flag is a mask, not a feature
        rock_vector_count = (rock_token_size - 1 - rock_scalar_count) // 2
        boundary_vector_count = (boundary_token_size - 1 - boundary_scalar_count) // 2
        self.observer_embed = EquivariantBlock(observer_scalar_count, observer_vector_count, *counts)
        def with_observer(scalars: int, vectors: int) -> EquivariantBlock: # the other tokens are embedded with it
            return EquivariantBlock(scalars + observer_scalar_count, vectors + observer_vector_count, *counts)
        self.boundary_embed = with_observer(boundary_scalar_count, boundary_vector_count)
        self.star_embed = with_observer(star_scalar_count, star_vector_count)
        self.rock_embed = with_observer(rock_scalar_count, rock_vector_count)
        self.pool1 = EquivariantPool(scalar_count, vector_count, heads) # the tokens of one view into one bundle
        self.compare1 = EquivariantBlock(scalar_count, vector_count, *counts) # the first place one token meets another
        self.recall2 = Recall(scalar_count, vector_count, heads, ring_stride1) # recent memories, starting at zero
        self.recall3 = Recall(scalar_count, vector_count, heads, ring_stride2) # memories spaced further apart
        self.value_head = InvariantHead(*counts, 1) # takes the sum of the summaries
        self.stop_head = InvariantHead(*counts, 1, quiet=True) # the advantage of stopping, from the same sum
        self.thrust_head = ThrustHead(scalar_count, vector_count) # the advantage of each thrust
    # embed adds the observer to each token and pulls out whether it is hidden
    def embed(self, block: nn.Module, tokens: Tensor, scalar_count: int, observer: Bundle) -> tuple[Bundle, Tensor]:
        bundle, hidden = read(tokens, scalar_count) # (batch, token_count, ...), (batch, token_count)
        token_count = tokens.shape[1]
        observer_bundle = Bundle(
            observer.scalars[:, None, :].expand(-1, token_count, -1), 
            observer.vectors[:, None, :].expand(-1, token_count, -1)) # the observer beside each token
        return block(concat([bundle, observer_bundle], dim=-1)), hidden
    def encode1(self, archive: Archive) -> Bundle: # one summary for each observation, magnitude normalized
        observer, _ = read(archive.observer.flatten(end_dim=-2), observer_scalar_count, flagged=False) # (batch, ...)
        boundary = archive.boundary.flatten(end_dim=-3) # (batch, 1, 3)
        stars = archive.stars.flatten(end_dim=-3) # (batch, star_view_count, 4)
        rocks = archive.rocks.flatten(end_dim=-3) # (batch, rock_view_count, 6)
        batch = stars.shape[0]
        embedded = self.observer_embed(observer)
        observer_token = Bundle(embedded.scalars[:, None, :], embedded.vectors[:, None, :]) # (batch, 1, ...)
        boundary_tokens, boundary_hidden = self.embed(self.boundary_embed, boundary, boundary_scalar_count, observer)
        star_tokens, star_hidden = self.embed(self.star_embed, stars, star_scalar_count, observer)
        rock_tokens, rock_hidden = self.embed(self.rock_embed, rocks, rock_scalar_count, observer)
        tokens = concat([observer_token, boundary_tokens, star_tokens, rock_tokens], dim=1) # (batch, token_count, ...)
        observer_hidden = torch.zeros(batch, 1, dtype=torch.bool) # the observer token is never hidden
        hidden = torch.cat([observer_hidden, boundary_hidden, star_hidden, rock_hidden], dim=1) # (batch, token_count)
        return pack(self.compare1(self.pool1(tokens, hidden))) # (batch, scalar_count), (batch, vector_count)
    def recall(self, archive: Archive, summary1: Bundle, memories1: Bag, memories2: Bag) -> tuple[Bundle, Bundle]:
        position = archive.position.flatten(end_dim=-2) # (batch, 2)
        time = archive.time.flatten(end_dim=-2) # (batch, 1)
        summary2 = self.recall2(summary1, memories1, position, time) # the query is made from summary1
        summary3 = self.recall3(add(summary1, summary2), memories2, position, time) # the query is made from both
        return summary2, summary3
    def judge(self, summary: Bundle) -> Tensor: # one value for each summed summary
        return self.value_head(summary).squeeze(-1) # (batch,)
    def advantage(self, summary: Bundle) -> Tensor: # how much better each action is than what the bot usually does
        return torch.cat([self.stop_head(summary), self.thrust_head(summary)], dim=-1) # (batch, actions), stop first
    def summarize(self, archive: Archive, memories1: Bag, memories2: Bag) -> Bundle: # the sum of the three levels
        summary1 = self.encode1(archive)
        summary2, summary3 = self.recall(archive, summary1, memories1, memories2)
        return add(add(summary1, summary2), summary3) # (batch, scalar_count), (batch, vector_count)
    def value(self, archive: Archive, memories1: Bag, memories2: Bag) -> Tensor: # the archive's leading shape back
        lead = archive.observer.shape[:-1] # (worlds, agents) when acting, (samples,) when training
        return self.judge(self.summarize(archive, memories1, memories2)).reshape(lead)
    def Q(self, archive: Archive, memories1: Bag, memories2: Bag, action: Tensor) -> Tensor: # the action-value function
        summary = self.summarize(archive, memories1, memories2)
        advantage = self.advantage(summary).gather(-1, action.reshape(-1, 1)).squeeze(-1) # (batch,)
        return (self.judge(summary) + advantage).reshape(action.shape) # the action's shape in and out
    def think(self, archive: Archive, memories1: Bag, memories2: Bag) -> tuple[Tensor, Bundle, Bundle]:
        lead = archive.observer.shape[:-1] # (worlds, agents)
        with torch.no_grad():
            token1 = self.encode1(archive) # (worlds * agents, ...), the present
            summary2, summary3 = self.recall(archive, token1, memories1, memories2)
            token2 = add(token1, summary2) # the present with what level 2 recalled
            advantage = self.advantage(add(token2, summary3)) # (worlds * agents, actions)
            best = advantage == advantage.max(dim=-1, keepdim=True).values # more than one action only in a tie
            choice = torch.where(best, torch.rand_like(advantage), -1.0).argmax(dim=-1) # a tie is settled at random
        return choice.reshape(lead), token1, token2 # the tokens are remembered
