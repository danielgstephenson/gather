import torch
from torch import Tensor
from observe import Observation

def rotate(vectors: Tensor, angle: Tensor) -> Tensor:
    cos, sin = angle.cos(), angle.sin()
    x, y = vectors[..., 0], vectors[..., 1]
    return torch.stack([cos * x - sin * y, sin * x + cos * y], dim=-1)


# The worlds have no preferred direction, but the bot can. A bot that drifts east when it sees
# nothing fills the data with eastward samples, the value is fitted to them, and the habit persists.
# Turning each world by a random angle turns the bot's habits too, which spreads any such tilt
# evenly around the compass. For a bot with no directional habit this changes nothing.
def rotate_observation(observation: Observation) -> Observation:
    angle = 2 * torch.pi * torch.rand(observation.own.shape[0]) # (samples,), one random rotation per sample
    own = observation.own.clone()
    own[:, 0:2] = rotate(own[:, 0:2], angle) # own velocity
    own[:, 3:5] = rotate(own[:, 3:5], angle) # blade position
    own[:, 5:7] = rotate(own[:, 5:7], angle) # blade velocity
    boundary = observation.boundary.clone()
    boundary[..., 0:2] = rotate(boundary[..., 0:2], angle[:, None]) # (samples, 1, 2)
    stars = observation.stars.clone()
    stars[..., 0:2] = rotate(stars[..., 0:2], angle[:, None]) # (samples, star_view_count, 2)
    return Observation(own=own, boundary=boundary, stars=stars)