# The model. Its values do not change under a global turn, and its choice of thrust turns with the world.

import torch
from torch import nn, Tensor
from observe import Archive
from memory import Bag
from recall import Recall
from equivariance import Bundle, EquivariantBlock, EquivariantPool, Mix
from equivariance import add, concat, get_invariants, pack, split
from config import *

# The read function converts a batch of tokens into a bundle and a mask.
# The mask is true for a hidden token. A token without a seen flag is never hidden.
def read(tokens: Tensor, scalar_count: int, flagged: bool = True) -> tuple[Bundle, Tensor]:
    body = tokens[..., :-1] if flagged else tokens # everything but the seen flag
    hidden = tokens[..., -1] < 0.5 if flagged else torch.zeros(tokens.shape[:-1], dtype=torch.bool)
    return split(body, scalar_count), hidden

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
    def __call__(self, bundle: Bundle) -> Tensor: # gives a call the types of forward
        return super().__call__(bundle)

class ThrustHead(nn.Module): # one number for each thrust, which follows a global turn from one thrust to the next
    def __init__(self, scalar_count: int, vector_count: int):
        super().__init__()
        size = scalar_count + 2 * vector_count # the scalars, then each vector's parts along the thrust and to its left
        self.net = get_head(size, 1, size, quiet=True) # one network, shared by every thrust
    def forward(self, bundle: Bundle) -> Tensor: # (batch, actions - 1)
        along = bundle.vectors[:, None, :] * thrusts.conj()[:, None] # (batch, actions - 1, vector_count), complex
        scalars = bundle.scalars[:, None, :].expand(-1, along.shape[1], -1) # (batch, actions - 1, scalar_count)
        return self.net(torch.cat([scalars, along.real, along.imag], dim=-1)).squeeze(-1)
    def __call__(self, bundle: Bundle) -> Tensor: # gives a call the types of forward
        return super().__call__(bundle)

class Bot(nn.Module):
    def __init__(self, scalar_count: int = 32, vector_count: int = 16, heads: int = 8, narrow_count: int = 4):
        super().__init__()
        self.scalar_count, self.vector_count = scalar_count, vector_count # what a summary holds, for the rings
        counts = (scalar_count, vector_count, narrow_count) # what every block gives, and how many vectors it compares
        observer_vector_count = (observer_token_size - observer_scalar_count) // 2
        star_vector_count = (star_token_size - 1 - star_scalar_count) // 2 # the seen flag is a mask, not a feature
        rock_vector_count = (rock_token_size - 1 - rock_scalar_count) // 2
        boundary_vector_count = (boundary_token_size - 1 - boundary_scalar_count) // 2
        hazard_vector_count = (hazard_token_size - 1 - hazard_scalar_count) // 2
        other_agent_vector_count = (other_agent_token_size - 1 - other_agent_scalar_count) // 2
        self.observer_embed = EquivariantBlock(observer_scalar_count, observer_vector_count, *counts)
        def with_observer(scalars: int, vectors: int) -> EquivariantBlock: # the other tokens are embedded with it
            return EquivariantBlock(scalars + observer_scalar_count, vectors + observer_vector_count, *counts)
        self.boundary_embed = with_observer(boundary_scalar_count, boundary_vector_count)
        self.star_embed = with_observer(star_scalar_count, star_vector_count)
        self.rock_embed = with_observer(rock_scalar_count, rock_vector_count)
        self.hazard_embed = with_observer(hazard_scalar_count, hazard_vector_count)
        self.harvester_embed = with_observer(other_agent_scalar_count, other_agent_vector_count) # another harvester
        self.attacker_embed = with_observer(other_agent_scalar_count, other_agent_vector_count) # another attacker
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
        hazards = archive.hazards.flatten(end_dim=-3) # (batch, hazard_view_count, 5)
        harvesters = archive.harvesters.flatten(end_dim=-3) # (batch, harvester_view_count, 9)
        attackers = archive.attackers.flatten(end_dim=-3) # (batch, attacker_view_count, 9)
        batch = stars.shape[0]
        embedded = self.observer_embed(observer)
        observer_token = Bundle(embedded.scalars[:, None, :], embedded.vectors[:, None, :]) # (batch, 1, ...)
        boundary_tokens, boundary_hidden = self.embed(self.boundary_embed, boundary, boundary_scalar_count, observer)
        star_tokens, star_hidden = self.embed(self.star_embed, stars, star_scalar_count, observer)
        rock_tokens, rock_hidden = self.embed(self.rock_embed, rocks, rock_scalar_count, observer)
        hazard_tokens, hazard_hidden = self.embed(self.hazard_embed, hazards, hazard_scalar_count, observer)
        embed_harvesters = (self.harvester_embed, harvesters, other_agent_scalar_count)
        harvester_tokens, harvester_hidden = self.embed(*embed_harvesters, observer)
        embed_attackers = (self.attacker_embed, attackers, other_agent_scalar_count)
        attacker_tokens, attacker_hidden = self.embed(*embed_attackers, observer)
        tokens = [observer_token, boundary_tokens, star_tokens, rock_tokens, hazard_tokens]
        tokens = [*tokens, harvester_tokens, attacker_tokens]
        observer_hidden = torch.zeros(batch, 1, dtype=torch.bool) # the observer token is never hidden
        hidden = [observer_hidden, boundary_hidden, star_hidden, rock_hidden, hazard_hidden]
        hidden = [*hidden, harvester_hidden, attacker_hidden]
        pooled = self.pool1(concat(tokens, dim=1), torch.cat(hidden, dim=1)) # over (batch, token_count, ...)
        return pack(self.compare1(pooled)) # (batch, scalar_count), (batch, vector_count)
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
