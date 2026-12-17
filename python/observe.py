from __future__ import annotations
from typing import TYPE_CHECKING, NamedTuple
import torch
from torch import Tensor
from config import *
from vectors import magnitude
if TYPE_CHECKING:
    from simulation import Simulation

class Archive(NamedTuple):
    observer: Tensor # (..., observer_size)
    boundary: Tensor # (..., 1, boundary_token_size)
    stars: Tensor # (..., star_view_count, star_token_size)
    rocks: Tensor # (..., rock_view_count, rock_token_size)
    position: Tensor # (..., 2), where the observer was, absolute; the model only ever uses differences
    time: Tensor # (..., 1), when the observation was taken

def observer_tokens(sim: Simulation) -> Tensor:
    own_position = sim.position[:, sim.agent_ids] # (worlds, agents, 2)
    velocity = sim.velocity[:, sim.agent_ids] / max_speed # (worlds, agents, 2)
    score = sim.score[:, :, None] / 200 # (worlds, agents, 1)
    blade_position = (sim.position[:, sim.blade_ids] - own_position) / view_radius # (worlds, agents, 2)
    blade_velocity = sim.velocity[:, sim.blade_ids] / max_speed # (worlds, agents, 2)
    return torch.cat([score, velocity, blade_position, blade_velocity], dim=-1) # (worlds, agents, 7), the scalar first

def boundary_tokens(sim: Simulation) -> Tensor:
    own_position = sim.position[:, sim.agent_ids] # (worlds, agents, 2)
    center_distance = magnitude(own_position, keepdim=True) # (worlds, agents, 1)
    boundary_distance = sim.world_radius[:, None, None] - center_distance # (worlds, agents, 1)
    outward = own_position / center_distance.clamp(min=1e-12) # (worlds, agents, 2)
    offset = outward * boundary_distance # (worlds, agents, 2)
    seen = (boundary_distance < view_radius).to(physics_dtype) # (worlds, agents, 1), 1 when the boundary is in view
    token = torch.cat([offset / view_radius, seen], dim=-1) * seen # (worlds, agents, 3), all zero when out of view
    return token[:, :, None, :] # (worlds, agents, 1, 3), one token

def star_tokens(sim: Simulation) -> Tensor:
    position = sim.position[:, sim.star_ids] # (worlds, stars, 2), absolute
    charge = sim.charge[:, :, None] # (worlds, stars, 1)
    return torch.cat([position, charge], dim=-1) # (worlds, stars, 3)

def near_star_tokens(sim: Simulation, star_tokens: Tensor, k: int) -> Tensor:
    own_position = sim.position[:, sim.agent_ids] # (worlds, agents, 2)
    offset = star_tokens[:, None, :, :2] - own_position[:, :, None, :] # (worlds, agents, stars, 2)
    charge = star_tokens[:, None, :, 2:].expand(-1, len(sim.agents), -1, -1) # (worlds, agents, stars, 1)
    radius = sim.collection_radius[:, None, :, None] # (worlds, 1, stars, 1)
    distance = magnitude(offset, keepdim=True) - radius # (worlds, agents, stars, 1), to the star's edge
    seen = (distance < view_radius).to(physics_dtype) # (worlds, agents, stars, 1), 1 for a star with any part in view
    tokens = torch.cat([charge, offset / view_radius, seen], dim=-1) # (worlds, agents, stars, 4), the scalar first
    order = distance.argsort(dim=2) # (worlds, agents, stars, 1), nearest edge first
    tokens = torch.take_along_dim(tokens, order, dim=2) # sorted by distance
    tokens = tokens * tokens[..., -1:] # all zero when out of view
    return tokens[:, :, :k, :] # (worlds, agents, k, 4), the nearest k

def near_rock_tokens(sim: Simulation, k: int) -> Tensor:
    own_position = sim.position[:, sim.agent_ids] # (worlds, agents, 2)
    offset = sim.position[:, None, sim.rock_ids] - own_position[:, :, None, :] # (worlds, agents, rocks, 2), to the centre
    shape = offset.shape[:3] # (worlds, agents, rocks)
    velocity = sim.velocity[:, None, sim.rock_ids].expand(*shape, 2) / max_speed # (worlds, agents, rocks, 2)
    radius = sim.radius[:, None, sim.rock_ids, None].expand(*shape, 1) # (worlds, agents, rocks, 1)
    distance = magnitude(offset, keepdim=True) - radius # (worlds, agents, rocks, 1), to the rock's edge
    seen = (distance < view_radius).to(physics_dtype) # (worlds, agents, rocks, 1), 1 for a rock with any part in view
    tokens = torch.cat([radius / view_radius, offset / view_radius, velocity, seen], dim=-1) # (worlds, agents, rocks, 6)
    order = distance.argsort(dim=2) # (worlds, agents, rocks, 1), nearest edge first
    tokens = torch.take_along_dim(tokens, order, dim=2) # sorted by distance
    tokens = tokens * tokens[..., -1:] # all zero when out of view
    return tokens[:, :, :k, :] # (worlds, agents, k, 6), the nearest k

def observe(sim: Simulation) -> Archive:
    return Archive(
        observer=observer_tokens(sim),
        boundary=boundary_tokens(sim),
        stars=near_star_tokens(sim, star_tokens(sim), star_view_count),
        rocks=near_rock_tokens(sim, rock_view_count),
        position=sim.position[:, sim.agent_ids, :],
        time=sim.time[:, None, :].expand(-1, agent_count, -1).clone()
    )