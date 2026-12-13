import os
from typing import Any
import torch
from torch import nn, Tensor
from observe import Archive
from remember import Memory
from rotate import rotate
from config import action_tensor, observer_size, star_token_size, boundary_token_size, view_radius, time_step, memory_stride, summary_width


class Pool(nn.Module): # one vector for each bag of tokens: attention with a single learned query
    def __init__(self, embed_size: int, heads: int):
        super().__init__()
        self.heads = heads
        head_size = embed_size // heads
        self.query = nn.Parameter(torch.randn(heads, head_size) / head_size ** 0.5) # (heads, head_size), a learned question for each head, the same for every bag
        self.key = nn.Linear(embed_size, embed_size) # what each token is matched against the question by
        self.value = nn.Linear(embed_size, embed_size) # what each token contributes when it is chosen
        self.out = nn.Linear(embed_size, embed_size) # mixes the heads' answers into one vector
    def forward(self, vectors: Tensor, hidden: Tensor) -> Tensor: # vectors is (batch, token_count, embed_size), hidden is (batch, token_count)
        keys = self.key(vectors).unflatten(-1, (self.heads, -1)) # (batch, token_count, heads, head_size)
        values = self.value(vectors).unflatten(-1, (self.heads, -1)) # (batch, token_count, heads, head_size)
        scores = (keys * self.query).sum(dim=-1) / keys.shape[-1] ** 0.5 # (batch, token_count, heads), how well each token answers each head's question
        scores = scores.masked_fill(hidden[:, :, None], float('-inf')) # hidden tokens get no weight
        weights = scores.softmax(dim=1) # (batch, token_count, heads), summing to 1 over the tokens
        pooled = (weights[..., None] * values).sum(dim=1).flatten(start_dim=1) # (batch, embed_size)
        return self.out(pooled) # (batch, embed_size)

class Bot(nn.Module):
    def __init__(self, embed_size: int = 64, heads: int = 4):
        super().__init__()
        star_size = star_token_size - 1 # the seen flag is a mask, not a feature
        boundary_size = boundary_token_size - 1 # the seen flag is a mask, not a feature
        self.observer_embed = nn.Sequential(nn.Linear(observer_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size))
        self.star_embed = nn.Sequential(nn.Linear(star_size + observer_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size)) 
        self.boundary_embed = nn.Sequential(nn.Linear(boundary_size + observer_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size))
        self.pool1 = Pool(embed_size, heads) # the tokens of one view into a snapshot
        self.value_head = nn.Sequential(nn.Linear(embed_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size), nn.SiLU(), nn.Linear(embed_size, 1))
        self.embed1 = nn.Sequential(nn.Linear(embed_size + 3, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size)) # offset in space and time from the reader
        self.pool2 = Pool(embed_size, heads) # pool a bag of embed1
    def embed(self, net: nn.Module, tokens: Tensor, observer: Tensor) -> tuple[Tensor, Tensor]:
        context = observer[:, None, :].expand(-1, tokens.shape[1], -1) # (batch, token_count, observer_size)
        features = torch.cat([tokens[..., :-1], context], dim=-1) # (batch, token_count, token_size - 1 + observer_size)
        hidden = tokens[..., -1] < 0.5 # (batch, token_count), which rows are hidden
        return net(features), hidden # (batch, token_count, embed_size), (batch, token_count)
    def encode(self, archive: Archive) -> Tensor: # one vector for each observation
        observer = archive.observer.flatten(end_dim=-2) # (batch, observer_size)
        boundary = archive.boundary.flatten(end_dim=-3) # (batch, 1, 3)
        stars = archive.stars.flatten(end_dim=-3) # (batch, star_view_count, 4)
        batch = observer.shape[0]
        boundary_vectors, boundary_hidden = self.embed(self.boundary_embed, boundary, observer)
        star_vectors, star_hidden = self.embed(self.star_embed, stars, observer)
        observer_vector = self.observer_embed(observer)[:, None, :] # (batch, 1, embed_size)
        vectors = torch.cat([observer_vector, boundary_vectors, star_vectors], dim=1) # (batch, token_count, embed_size)
        hidden = torch.cat([torch.zeros(batch, 1, dtype=torch.bool), boundary_hidden, star_hidden], dim=1) # (batch, token_count)
        return self.pool1(vectors, hidden) # (batch, embed_size)
    def summarize(self, memory: Memory, position: Tensor, time: Tensor) -> Tensor: # one vector for each bag of memories, as read from a place and time
        displacement = (memory.position - position[:, None, :]) / view_radius # (batch, summary_width, 2)
        age = (time[:, None, :] - memory.time) / (summary_width * memory_stride * time_step) # (batch, summary_width, 1), 1 for the oldest memory a full bag can hold
        tokens = torch.cat([memory.vector, displacement, age], dim=-1) # (batch, summary_width, embed_size + 3)
        blank = torch.zeros_like(tokens[:, :1]) # (batch, 1, embed_size + 3), stands for "no memory" and is never hidden
        tokens = torch.cat([tokens, blank], dim=1) # (batch, summary_width + 1, embed_size + 3)
        hidden = torch.cat([memory.hidden, torch.zeros_like(memory.hidden[:, :1])], dim=1) # (batch, summary_width + 1)
        vectors = self.embed1(tokens) # (batch, summary_width + 1, embed_size)
        return self.pool2(vectors, hidden) # (batch, embed_size)
    def value(self, archive: Archive) -> Tensor: # any leading shape in, the same leading shape out
        lead = archive.observer.shape[:-1] # (worlds, agents) when acting, (samples,) when training
        snapshot = self.encode(archive) # (batch, embed_size)
        value = self.value_head(snapshot).squeeze(-1) # (batch,)
        return value.reshape(lead) # the same leading shape as the archive
    def think(self, archive: Archive) -> tuple[Tensor, Tensor, Tensor]:
        with torch.enable_grad():
            velocity = archive.observer[..., :2].detach().requires_grad_(True) # (worlds, agents, 2)
            observer = torch.cat([velocity, archive.observer[..., 2:]], dim=-1) # (worlds, agents, observer_size)
            snapshot = self.encode(archive._replace(observer=observer)) # (worlds * agents, embed_size)
            value = self.value_head(snapshot).squeeze(-1).reshape(velocity.shape[:-1]) # (worlds, agents)
            gradient = torch.autograd.grad(value.sum(), velocity)[0] # (worlds, agents, 2), how the value changes with observer velocity
        scores = gradient @ action_tensor.T # (worlds, agents, 9), how much each thrust raises the value
        return scores.argmax(dim=-1), value.detach(), snapshot.detach() # the best thrust and the value, each (worlds, agents), and the snapshot they came from

checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
checkpoint_stem = os.path.join(checkpoint_dir, 'checkpoint')
checkpoint_path = checkpoint_stem + '.pt'
os.makedirs(checkpoint_dir, exist_ok=True)

def load_checkpoint(model: Bot, device: torch.device) -> dict[str, Any] | None:
    if not os.path.exists(checkpoint_path):
        return None
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=device)
    model.load_state_dict(checkpoint['model'])
    return checkpoint