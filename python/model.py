import os
from typing import Any
import torch
from torch import nn, Tensor
from observe import Archive
from memory import Bag, get_turn, turning_pairs
from config import *

class Pool(nn.Module): # one vector for each bag of tokens: attention with a single learned query
    def __init__(self, embed_size: int, heads: int):
        super().__init__()
        self.heads = heads
        head_size = embed_size // heads
        self.query = nn.Parameter(torch.randn(heads, head_size) / head_size ** 0.5) # (heads, head_size)
        self.key = nn.Linear(embed_size, embed_size) # what each token is matched against the question by
        self.value = nn.Linear(embed_size, embed_size) # what each token contributes when it is chosen
        self.out = nn.Linear(embed_size, embed_size) # mixes the heads' answers into one vector
    def forward(self, vectors: Tensor, hidden: Tensor) -> Tensor: # vectors (batch,token_count,embed_size), hidden (batch,token_count)
        keys = self.key(vectors).unflatten(-1, (self.heads, -1)) # (batch, token_count, heads, head_size)
        values = self.value(vectors).unflatten(-1, (self.heads, -1)) # (batch, token_count, heads, head_size)
        scores = (keys * self.query).sum(dim=-1) / keys.shape[-1] ** 0.5 # (batch, token_count, heads)
        scores = scores.masked_fill(hidden[:, :, None], float('-inf')) # hidden tokens get no weight
        weights = scores.softmax(dim=1) # (batch, token_count, heads), summing to 1 over the tokens
        pooled = (weights[..., None] * values).sum(dim=1).flatten(start_dim=1) # (batch, embed_size)
        return self.out(pooled) # (batch, embed_size)

still_pairs = 10 # pairs of a query or key that are not rotated, for matching on content alone

class Recall(nn.Module): # one vector for each recaller: rotary attention over its bag of memories
    def __init__(self, embed_size: int, heads: int, stride: int): # stride is the simulation steps between memories
        super().__init__()
        self.heads, self.stride = heads, stride
        self.key_size = 2 * (turning_pairs + still_pairs) # the rotated pairs, each side by side, then the rest
        scale = self.key_size ** -0.5
        self.base = nn.Parameter(scale * torch.randn(heads, self.key_size)) # the query before the recaller adds to it
        self.ask = nn.Linear(embed_size, heads * self.key_size) # what the recaller adds to the query
        self.key = nn.Linear(embed_size, self.key_size) # what each memory is matched by, shared by the heads
        self.blank = nn.Parameter(scale * torch.randn(self.key_size)) # the key of "no memory"
        self.out = nn.Linear(heads * (embed_size + 3), embed_size) # reads each head's pooled memory, offset and age
        for layer in (self.ask, self.out): # the recaller starts with no say in the query, and the result at zero
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
    def rotate(self, vectors: Tensor, turn: Tensor) -> Tensor: # (..., key_size) in and out
        pairs = vectors[..., :2 * turning_pairs].unflatten(-1, (turning_pairs, 2)) # (..., turning_pairs, 2)
        turned = torch.view_as_real(torch.view_as_complex(pairs) * turn) # each pair read as one complex number
        return torch.cat([turned.flatten(start_dim=-2), vectors[..., 2 * turning_pairs:]], dim=-1) # the rest unchanged
    def forward(self, summary: Tensor, bag: Bag, position: Tensor, time: Tensor) -> Tensor:
        batch, width = bag.hidden.shape # summary (batch, embed_size), position (batch, 2), time (batch, 1)
        query = self.base + self.ask(summary).view(batch, self.heads, self.key_size) # (batch, heads, key_size)
        turn = get_turn(position, time, self.stride) # (batch, turning_pairs), for the recaller's time and place
        turned = self.rotate(query, turn[:, None, :]) # (batch, heads, key_size)
        keys = self.rotate(self.key(bag.summary), bag.turn) # (batch, width, key_size)
        scores = keys @ turned.transpose(1, 2) # (batch, width, heads), only differences in time and place survive
        scores = scores.masked_fill(bag.hidden[:, :, None], float('-inf')) # hidden memories get no weight
        blank = (query @ self.blank)[:, None, :] # (batch, 1, heads), neither side rotated
        weights = (torch.cat([scores, blank], dim=1) / self.key_size ** 0.5).softmax(dim=1)[:, :width]
        weights = weights.transpose(1, 2).contiguous() # (batch, heads, width), laid out afresh for the products below
        offset = (bag.position - position[:, None, :]) / view_radius # (batch, width, 2), to where a memory was made
        age = (time[:, None, :] - bag.time) / (width * self.stride * time_step) # (batch, width, 1), 1 after a full bag
        tags = torch.cat([offset, age], dim=-1) # (batch, width, 3)
        pooled = torch.cat([weights @ bag.summary, weights @ tags], dim=-1) # (batch, heads, embed_size + 3)
        return self.out(pooled.flatten(start_dim=1)) # (batch, embed_size)

class Bot(nn.Module):
    def __init__(self, embed_size: int = 64, heads: int = 4):
        super().__init__()
        star_size = star_token_size - 1 # the seen flag is a mask, not a feature
        boundary_size = boundary_token_size - 1 # the same for the boundary
        rock_size = rock_token_size - 1 # and for a rock
        self.observer_embed = nn.Sequential(
            nn.Linear(observer_token_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size))
        self.boundary_embed = nn.Sequential(
            nn.Linear(boundary_size + observer_token_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size))
        self.star_embed = nn.Sequential(
            nn.Linear(star_size + observer_token_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size))
        self.rock_embed = nn.Sequential(
            nn.Linear(rock_size + observer_token_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size))
        self.pool1 = Pool(embed_size, heads) # the tokens of one view into a summary
        self.recall2 = Recall(embed_size, heads, ring_stride1) # recent memories into a summary, starting at zero
        self.recall3 = Recall(embed_size, heads, ring_stride2) # the same over memories spaced further apart
        self.value_head = nn.Sequential( # takes the sum of the summaries
            nn.Linear(embed_size, embed_size), nn.SiLU(),
            nn.Linear(embed_size, embed_size), nn.SiLU(),
            nn.Linear(embed_size, 1))
        last = nn.Linear(embed_size, action_count)
        nn.init.zeros_(last.weight) # no action is better than another until training says so
        nn.init.zeros_(last.bias)
        self.advantage_head = nn.Sequential( # takes the same sum, and gives a number for each action
            nn.Linear(embed_size, embed_size), nn.SiLU(),
            nn.Linear(embed_size, embed_size), nn.SiLU(), last)
    # embed adds information about the observer to each token and pulls out whether it is hidden
    def embed(self, net: nn.Module, tokens: Tensor, observer: Tensor) -> tuple[Tensor, Tensor]:
        context = observer[:, None, :].expand(-1, tokens.shape[1], -1) # (batch, token_count, observer_size)
        features = torch.cat([tokens[..., :-1], context], dim=-1) # everything but the seen flag, then the observer
        hidden = tokens[..., -1] < 0.5 # (batch, token_count), the seen flag says which rows are hidden
        return net(features), hidden # (batch, token_count, embed_size), (batch, token_count)
    def encode1(self, archive: Archive) -> Tensor: # one summary for each observation, magnitude normalized
        observer = archive.observer.flatten(end_dim=-2) # (batch, observer_size)
        boundary = archive.boundary.flatten(end_dim=-3) # (batch, 1, 3)
        stars = archive.stars.flatten(end_dim=-3) # (batch, star_view_count, 4)
        rocks = archive.rocks.flatten(end_dim=-3) # (batch, rock_view_count, 6)
        batch = observer.shape[0]
        observer_token = self.observer_embed(observer)[:, None, :] # (batch, 1, embed_size)
        boundary_tokens, boundary_hidden = self.embed(self.boundary_embed, boundary, observer)
        star_tokens, star_hidden = self.embed(self.star_embed, stars, observer)
        rock_tokens, rock_hidden = self.embed(self.rock_embed, rocks, observer)
        tokens = torch.cat([observer_token, boundary_tokens, star_tokens, rock_tokens], dim=1) # (batch, tokens, embed_size)
        shown = torch.zeros(batch, 1, dtype=torch.bool) # the observer token is never hidden
        hidden = torch.cat([shown, boundary_hidden, star_hidden, rock_hidden], dim=1) # (batch, token_count)
        return self.pack(self.pool1(tokens, hidden)) # (batch, embed_size)
    def recall(self, archive: Archive, summary1: Tensor, bag1: Bag, bag2: Bag) -> tuple[Tensor, Tensor]:
        position = archive.position.flatten(end_dim=-2) # (batch, 2)
        time = archive.time.flatten(end_dim=-2) # (batch, 1)
        summary2 = self.recall2(summary1, bag1, position, time) # the query is made from summary1
        summary3 = self.recall3(summary1 + summary2, bag2, position, time) # the query is made from both
        return summary2, summary3 # (batch, embed_size) each
    def pack(self, summary: Tensor) -> Tensor: # the summary's direction, at a fixed magnitude
        magnitude = summary.norm(dim=-1, keepdim=True).clamp(min=1e-6) # (batch, 1)
        return summary * (summary.shape[-1] ** 0.5 / magnitude) # (batch, embed_size), each number about 1 in size
    def judge(self, summary: Tensor) -> Tensor: # one value for each summed summary
        return self.value_head(summary).squeeze(-1) # (batch,)
    def advantage(self, summary: Tensor) -> Tensor: # how much better each action is than what the bot usually does
        return self.advantage_head(summary) # (batch, actions)
    def summarize(self, archive: Archive, bag1: Bag, bag2: Bag) -> Tensor: # the sum of the three levels' summaries
        summary1 = self.encode1(archive) # (batch, embed_size)
        summary2, summary3 = self.recall(archive, summary1, bag1, bag2)
        return summary1 + summary2 + summary3 # (batch, embed_size)
    def value(self, archive: Archive, bag1: Bag, bag2: Bag) -> Tensor: # the archive's leading shape in and out
        lead = archive.observer.shape[:-1] # (worlds, agents) when acting, (samples,) when training
        return self.judge(self.summarize(archive, bag1, bag2)).reshape(lead)
    def Q(self, archive: Archive, bag1: Bag, bag2: Bag, action: Tensor) -> Tensor: # the action-value function 
        summary = self.summarize(archive, bag1, bag2) # (batch, embed_size)
        advantage = self.advantage(summary).gather(-1, action.reshape(-1, 1)).squeeze(-1) # (batch,)
        return (self.judge(summary) + advantage).reshape(action.shape) # the action's shape in and out
    def think(self, archive: Archive, bag1: Bag, bag2: Bag) -> tuple[Tensor, Tensor, Tensor]:
        lead = archive.observer.shape[:-1] # (worlds, agents)
        with torch.no_grad():
            summary1 = self.encode1(archive) # (worlds * agents, embed_size)
            summary2, summary3 = self.recall(archive, summary1, bag1, bag2)
            sum2 = summary1 + summary2 # (worlds * agents, embed_size)
            action = self.advantage(sum2 + summary3).argmax(dim=-1).reshape(lead) # (worlds, agents), the best action
        return action, summary1, sum2 # the last two are remembered
    
checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints', 'backup 2026-12-16-F')
checkpoint_stem = os.path.join(checkpoint_dir, 'checkpoint')
checkpoint_path = checkpoint_stem + '.pt'
os.makedirs(checkpoint_dir, exist_ok=True)

def load_checkpoint(model: Bot, device: torch.device) -> dict[str, Any] | None:
    if not os.path.exists(checkpoint_path):
        return None
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=device)
    model.load_state_dict(checkpoint['model'])
    return checkpoint