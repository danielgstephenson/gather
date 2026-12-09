import os
from typing import Any
from torch import nn, Tensor
import torch
import torch.nn.functional as F

class BotModel(nn.Module):
    def __init__(self, observation_size: int, brain_size: int):
        super().__init__()
        width = 64
        layer_count = 4
        self.observation_size = observation_size
        self.brain_size = brain_size
        self.projection = nn.Linear(observation_size + brain_size, width)
        self.layer_norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(layer_count)])
        self.final_norm = nn.LayerNorm(width)
        self.hidden_layers = nn.ModuleList([nn.Linear(width, width) for _ in range(layer_count)])
        self.output_layer = nn.Linear(width, 1)
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)
        self.gap_layer = nn.Linear(observation_size + brain_size, brain_size, bias=False)
        self.noise = 0.01
    def forward(self, state: Tensor) -> Tensor:
        z = self.projection(state)
        for norm, layer in zip(self.layer_norms, self.hidden_layers):
            z = z + layer(F.celu(norm(z)))
        return self.output_layer(self.final_norm(z)).squeeze(-1)  # (c, agents)
    def __call__(self, state: Tensor) -> Tensor:
        return super().__call__(state)
    def value(self, state: Tensor) -> Tensor:
        return super().__call__(state)
    def gap(self, state: Tensor) -> Tensor:
        return self.gap_layer(state) # (c, agents, brain_size)
    @torch.no_grad()
    def think(self, state: Tensor) -> tuple[Tensor,Tensor]:
        gap = self.gap(state)
        greedy = (gap > 0).to(gap.dtype)
        explore = torch.rand_like(gap) < self.noise
        policy = torch.where(gap > 0, 1 - self.noise, self.noise)
        return torch.where(explore, 1 - greedy, greedy), policy

checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint.pt')
os.makedirs(checkpoint_dir, exist_ok=True)

def load_checkpoint(model: BotModel, device: torch.device) -> dict[str, Any] | None:
    if not os.path.exists(checkpoint_path):
        return None
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=device)
    if checkpoint['brain_size'] != model.brain_size:
        raise ValueError(f"Checkpoint has brain size {checkpoint['brain_size']}, but the model uses {model.brain_size}")
    if checkpoint['observation_size'] != model.observation_size:
        raise ValueError(f"Checkpoint has observation size {checkpoint['observation_size']}, but the model uses {model.observation_size}")
    model.load_state_dict(checkpoint['model'])
    return checkpoint