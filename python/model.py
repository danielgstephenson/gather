import os
from typing import Any
import torch
from torch import nn, Tensor
from observe import Archive
from remember import Memory
from config import action_tensor, observer_size, star_token_size, boundary_token_size, view_radius, time_step, memory_stride, summary_width

class BotModel(nn.Module):
    def __init__(self, embed_size: int = 64, heads: int = 4):
        super().__init__()
        star_size = star_token_size - 1 # the seen flag is a mask, not a feature
        boundary_size = boundary_token_size - 1 # the seen flag is a mask, not a feature
        self.observer_embed = nn.Sequential(nn.Linear(observer_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size)) # the observer itself, a token that is never hidden
        self.star_embed = nn.Sequential(nn.Linear(star_size + observer_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size)) # one star, with the observer features as context
        self.boundary_embed = nn.Sequential(nn.Linear(boundary_size + observer_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size))
        self.query = nn.Parameter(torch.randn(embed_size) / embed_size ** 0.5) # a learned question, the same for every view
        self.pool = nn.MultiheadAttention(embed_size, heads, batch_first=True)
        self.value_head = nn.Sequential(nn.Linear(embed_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size), nn.SiLU(), nn.Linear(embed_size, 1))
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
        query = self.query.expand(batch, 1, -1) # (batch, 1, embed_size)
        pooled, _ = self.pool(query, vectors, vectors, key_padding_mask=hidden, need_weights=False) # (batch, 1, embed_size)
        return pooled[:, 0]
    def value(self, archive: Archive) -> Tensor: # any leading shape in, the same leading shape out
        lead = archive.observer.shape[:-1] # (worlds, agents) when acting, (samples,) when training
        snapshot = self.encode(archive) # (batch, embed_size)
        value = self.value_head(snapshot).squeeze(-1) # (batch,)
        return value.reshape(lead) # the same leading shape as the archive
    def think(self, archive: Archive) -> tuple[Tensor, Tensor]:
        with torch.enable_grad():
            velocity = archive.observer[..., :2].detach().requires_grad_(True) # (worlds, agents, 2)
            observer = torch.cat([velocity, archive.observer[..., 2:]], dim=-1) # (worlds, agents, observer_size)
            value = self.value(archive._replace(observer=observer)) # (worlds, agents)
            gradient = torch.autograd.grad(value.sum(), velocity)[0] # (worlds, agents, 2), how the value changes with observer velocity
        scores = gradient @ action_tensor.T # (worlds, agents, 9), how much each thrust raises the value
        return scores.argmax(dim=-1), value.detach() # (worlds,agents), (worlds,agents)

checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
checkpoint_stem = os.path.join(checkpoint_dir, 'checkpoint')
checkpoint_path = checkpoint_stem + '.pt'
os.makedirs(checkpoint_dir, exist_ok=True)

def load_checkpoint(model: BotModel, device: torch.device) -> dict[str, Any] | None:
    if not os.path.exists(checkpoint_path):
        return None
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=device)
    model.load_state_dict(checkpoint['model'])
    return checkpoint