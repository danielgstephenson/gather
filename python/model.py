import os
from typing import Any
from torch import nn, Tensor
import torch
from observe import Observation
from config import action_tensor

class BotModel(nn.Module):
    def __init__(self, token_sizes: dict[str, int], width: int = 64, heads: int = 4):
        super().__init__()
        self.token_sizes = token_sizes
        own_size = token_sizes['own']
        star_size = token_sizes['stars'] - 1 # the seen flag is a mask, not a feature
        boundary_size = token_sizes['boundary'] - 1
        self.star_embed = nn.Sequential(nn.Linear(star_size + own_size, width), nn.SiLU(), nn.Linear(width, width)) # one star, with the own features as context
        self.boundary_embed = nn.Sequential(nn.Linear(boundary_size + own_size, width), nn.SiLU(), nn.Linear(width, width))
        self.empty = nn.Parameter(torch.zeros(width)) # a token that is always present, so there is something to attend to when nothing is in view
        self.query = nn.Parameter(torch.randn(width) / width ** 0.5) # a learned question, the same for every view
        self.pool = nn.MultiheadAttention(width, heads, batch_first=True)
        self.value_head = nn.Sequential(nn.Linear(own_size + width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
    def embed(self, net: nn.Module, tokens: Tensor, own: Tensor) -> tuple[Tensor, Tensor]:
        context = own[:, None, :].expand(-1, tokens.shape[1], -1) # (batch, token_count, own_size)
        features = torch.cat([tokens[..., :-1], context], dim=-1) # (batch, token_count, token_size - 1 + own_size)
        present = tokens[..., -1] > 0.5 # (batch, token_count), which rows are real
        return net(features), present # (batch, token_count, width), (batch, token_count)
    def value(self, observation: Observation) -> Tensor: # any leading shape in, the same leading shape out
        lead = observation.own.shape[:-1] # (worlds, agents) when acting, (samples,) when training
        own = observation.own.flatten(end_dim=-2) # (batch, own_size)
        boundary = observation.boundary.flatten(end_dim=-3) # (batch, 1, 3)
        stars = observation.stars.flatten(end_dim=-3) # (batch, star_view_count, 4)
        batch = own.shape[0]
        boundary_vectors, boundary_present = self.embed(self.boundary_embed, boundary, own)
        star_vectors, star_present = self.embed(self.star_embed, stars, own)
        empty = self.empty.expand(batch, 1, -1) # (batch, 1, width)
        vectors = torch.cat([empty, boundary_vectors, star_vectors], dim=1) # (batch, token_count, width)
        present = torch.cat([torch.ones(batch, 1, dtype=torch.bool), boundary_present, star_present], dim=1) # (batch, token_count)
        query = self.query.expand(batch, 1, -1) # (batch, 1, width)
        pooled, _ = self.pool(query, vectors, vectors, key_padding_mask=~present, need_weights=False) # (batch, 1, width)
        value = self.value_head(torch.cat([own, pooled[:, 0]], dim=-1)).squeeze(-1) # (batch,)
        return value.reshape(lead) # the same leading shape as the observation
    def think(self, observation: Observation) -> Tensor:
        with torch.enable_grad():
            velocity = observation.own[..., :2].detach().requires_grad_(True) # (worlds, agents, 2)
            own = torch.cat([velocity, observation.own[..., 2:]], dim=-1) # (worlds, agents, own_size)
            value = self.value(observation._replace(own=own)) # (worlds, agents)
            gradient = torch.autograd.grad(value.sum(), velocity)[0] # (worlds, agents, 2), how the value changes with own velocity
        scores = gradient @ action_tensor.T # (worlds, agents, 9), how much each thrust raises the value
        return scores.argmax(dim=-1) # (worlds, agents), the index of the best thrust

checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
checkpoint_stem = os.path.join(checkpoint_dir, 'checkpoint')
checkpoint_path = checkpoint_stem + '.pt'
os.makedirs(checkpoint_dir, exist_ok=True)

def load_checkpoint(model: BotModel, device: torch.device) -> dict[str, Any] | None:
    if not os.path.exists(checkpoint_path):
        return None
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=device)
    if checkpoint['token_sizes'] != model.token_sizes:
        raise ValueError(f"Checkpoint has token sizes {checkpoint['token_sizes']}, but the model uses {model.token_sizes}")
    model.load_state_dict(checkpoint['model'])
    return checkpoint