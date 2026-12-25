# The model. Its values do not change under a global turn, and its choice of thrust turns with the world.
# It has no head for actions: a bot thrusts the way its value rises fastest with its own velocity.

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

Tokens = tuple[Bundle, Bundle] # the two tokens an agent remembers from one thought
own_velocity = slice(observer_scalar_count, observer_scalar_count + 2) # where an observer token holds its velocity
assert not action_tensor[0].any() # the first action is to stop, and every other is a thrust

def get_head(size_in: int, size_out: int, hidden_size: int) -> nn.Sequential: # an ordinary network
    first, middle = nn.Linear(size_in, hidden_size), nn.Linear(hidden_size, hidden_size)
    return nn.Sequential(first, nn.SiLU(), middle, nn.SiLU(), nn.Linear(hidden_size, size_out))

class InvariantHead(nn.Module): # numbers that a global turn leaves alone, from a bundle
    def __init__(self, scalar_count: int, vector_count: int, narrow_count: int, size_out: int):
        super().__init__()
        self.narrow = Mix(vector_count, narrow_count) # the vectors that are compared in pairs
        self.net = get_head(scalar_count + narrow_count ** 2, size_out, scalar_count + 2 * vector_count)
    def forward(self, bundle: Bundle) -> Tensor: # (batch, size_out)
        invariants = get_invariants(self.narrow(bundle.vectors)) # (batch, narrow_count ** 2)
        return self.net(torch.cat([bundle.scalars, invariants], dim=-1))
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
        other_agent_vector_count = (other_agent_token_size - 1 - other_agent_scalar_count) // 2
        self.observer_embed = EquivariantBlock(observer_scalar_count, observer_vector_count, *counts)
        def with_observer(scalars: int, vectors: int) -> EquivariantBlock: # the other tokens are embedded with it
            return EquivariantBlock(scalars + observer_scalar_count, vectors + observer_vector_count, *counts)
        self.boundary_embed = with_observer(boundary_scalar_count, boundary_vector_count)
        self.star_embed = with_observer(star_scalar_count, star_vector_count)
        self.rock_embed = with_observer(rock_scalar_count, rock_vector_count)
        self.harvester_embed = with_observer(other_agent_scalar_count, other_agent_vector_count) # another harvester
        self.attacker_embed = with_observer(other_agent_scalar_count, other_agent_vector_count) # another attacker
        self.pool1 = EquivariantPool(scalar_count, vector_count, heads) # the tokens of one view into one bundle
        self.compare1 = EquivariantBlock(scalar_count, vector_count, *counts) # the first place one token meets another
        self.recall2 = Recall(scalar_count, vector_count, heads, ring_stride1) # recent memories, starting at zero
        self.recall3 = Recall(scalar_count, vector_count, heads, ring_stride2) # memories spaced further apart
        self.value_head = InvariantHead(*counts, 1) # takes the sum of the summaries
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
        harvesters = archive.harvesters.flatten(end_dim=-3) # (batch, harvester_view_count, 9)
        attackers = archive.attackers.flatten(end_dim=-3) # (batch, attacker_view_count, 9)
        batch = stars.shape[0]
        embedded = self.observer_embed(observer)
        observer_token = Bundle(embedded.scalars[:, None, :], embedded.vectors[:, None, :]) # (batch, 1, ...)
        boundary_tokens, boundary_hidden = self.embed(self.boundary_embed, boundary, boundary_scalar_count, observer)
        star_tokens, star_hidden = self.embed(self.star_embed, stars, star_scalar_count, observer)
        rock_tokens, rock_hidden = self.embed(self.rock_embed, rocks, rock_scalar_count, observer)
        embed_harvesters = (self.harvester_embed, harvesters, other_agent_scalar_count)
        harvester_tokens, harvester_hidden = self.embed(*embed_harvesters, observer)
        embed_attackers = (self.attacker_embed, attackers, other_agent_scalar_count)
        attacker_tokens, attacker_hidden = self.embed(*embed_attackers, observer)
        tokens = [observer_token, boundary_tokens, star_tokens, rock_tokens, harvester_tokens, attacker_tokens]
        observer_hidden = torch.zeros(batch, 1, dtype=torch.bool) # the observer token is never hidden
        hidden = [observer_hidden, boundary_hidden, star_hidden, rock_hidden, harvester_hidden, attacker_hidden]
        pooled = self.pool1(concat(tokens, dim=1), torch.cat(hidden, dim=1)) # over (batch, token_count, ...)
        return pack(self.compare1(pooled)) # (batch, scalar_count), (batch, 2 * vector_count)
    def recall(self, archive: Archive, summary1: Bundle, memories1: Bag, memories2: Bag) -> tuple[Bundle, Bundle]:
        position = archive.position.flatten(end_dim=-2) # (batch, 2)
        time = archive.time.flatten(end_dim=-2) # (batch, 1)
        summary2 = self.recall2(summary1, memories1, position, time) # the query is made from summary1
        summary3 = self.recall3(add(summary1, summary2), memories2, position, time) # the query is made from both
        return summary2, summary3
    def judge(self, summary: Bundle) -> Tensor: # one value for each summed summary
        return self.value_head(summary).squeeze(-1) # (batch,)
    def summarize(self, archive: Archive, memories1: Bag, memories2: Bag) -> Bundle: # the sum of the three levels
        summary1 = self.encode1(archive)
        summary2, summary3 = self.recall(archive, summary1, memories1, memories2)
        return add(add(summary1, summary2), summary3) # (batch, scalar_count), (batch, 2 * vector_count)
    def value(self, archive: Archive, memories1: Bag, memories2: Bag) -> Tensor: # the archive's leading shape back
        lead = archive.observer.shape[:-1] # (worlds, agents) when acting, (samples,) when training
        return self.judge(self.summarize(archive, memories1, memories2)).reshape(lead)
    # appraise gives the agents' values, added up, as a function of their observer tokens, and the two tokens made
    # on the way. It is what think differentiates. An agent's value depends on no observer token but its own, so the
    # gradient of the sum holds each agent's own gradient.
    def appraise(self, observer: Tensor, archive: Archive, memories1: Bag, memories2: Bag) -> tuple[Tensor, Tokens]:
        token1 = self.encode1(archive._replace(observer=observer)) # (worlds * agents, ...), the present
        summary2, summary3 = self.recall(archive, token1, memories1, memories2)
        token2 = add(token1, summary2) # the present with what level 2 recalled
        return self.judge(add(token2, summary3)).sum(), (token1, token2)
    # think gives each agent's choice, the two tokens to remember, and the gradient the choice was made from.
    # The gradient is of the agent's value with respect to its own velocity: the way it would most like to be moving.
    # The agent takes the thrust that agrees with it most, and stops only when the gradient is zero.
    def think(self, archive: Archive, memories1: Bag, memories2: Bag) -> tuple[Tensor, Bundle, Bundle, Tensor]:
        observer = archive.observer.detach().clone().requires_grad_() # (worlds, agents, 7), to differentiate by
        with torch.enable_grad():
            total, (token1, token2) = self.appraise(observer, archive, memories1, memories2)
            slope, = torch.autograd.grad(total, observer) # (worlds, agents, 7), each value by its own observer
        gradient = slope[..., own_velocity] # (worlds, agents, 2)
        agreement = gradient @ action_tensor.T # (worlds, agents, actions), a dot product with each thrust, 0 for stop
        best = agreement == agreement.max(dim=-1, keepdim=True).values # every action, when the gradient is zero
        choice = torch.where(best, torch.rand_like(agreement), -1.0).argmax(dim=-1) # a tie is settled at random
        def keep(token: Bundle) -> Bundle: # a remembered token carries no graph
            return Bundle(token.scalars.detach(), token.vectors.detach())
        return choice, keep(token1), keep(token2), gradient # the tokens are remembered
