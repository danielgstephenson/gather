from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import Tensor
if TYPE_CHECKING:
    from observe import Archive

def rotate(vectors: Tensor, angle: Tensor) -> Tensor:
    cos, sin = angle.cos(), angle.sin()
    x, y = vectors[..., 0], vectors[..., 1]
    return torch.stack([cos * x - sin * y, sin * x + cos * y], dim=-1)


# The worlds have no preferred direction, but the bot can. A bot that drifts east when it sees
# nothing fills the data with eastward samples, the value is fitted to them, and the habit persists.
# Turning each world by a random angle turns the bot's habits too, which spreads any such tilt
# evenly around the compass. For a bot with no directional habit this changes nothing.
def rotate_archive(archive: Archive, angle: Tensor) -> Archive: # angle has the archive's leading shape, (worlds, agents) or (samples,)
    observer = archive.observer.clone()
    observer[..., 0:2] = rotate(observer[..., 0:2], angle) # observer velocity
    observer[..., 3:5] = rotate(observer[..., 3:5], angle) # blade position
    observer[..., 5:7] = rotate(observer[..., 5:7], angle) # blade velocity
    boundary = archive.boundary.clone()
    boundary[..., 0:2] = rotate(boundary[..., 0:2], angle[..., None]) # (..., 1, 2)
    stars = archive.stars.clone()
    stars[..., 0:2] = rotate(stars[..., 0:2], angle[..., None]) # (..., star_view_count, 2)
    position = rotate(archive.position, angle) # (..., 2), turned about the centre of the world
    return archive._replace(observer=observer, boundary=boundary, stars=stars, position=position)