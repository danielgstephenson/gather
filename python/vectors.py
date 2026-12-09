import torch
import torch.nn.functional as F
from torch import Tensor
from config import physics_dtype

def get_random_directions(*size: int)->Tensor:
    normals = torch.randn(*size, 2, dtype=physics_dtype)
    unit = F.normalize(normals, dim=-1)
    return unit

def get_random_vectors(*size: int, scale: float | Tensor) ->Tensor:
    directions = get_random_directions(*size)
    scales = scale*torch.sqrt(torch.rand(*size, dtype=physics_dtype)).unsqueeze(-1)
    return scales*directions

def magnitude(x: Tensor, keepdim: bool = False) -> Tensor:
    return x.norm(dim=-1, keepdim=keepdim)

def clamp_length(x: Tensor, bound: float) -> Tensor:
    return x * (bound / magnitude(x, keepdim=True).clamp(min=bound))

def saturate(x: Tensor, bound: float) -> Tensor:
    return clamp_length(x, bound) / bound