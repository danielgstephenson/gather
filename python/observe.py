from __future__ import annotations
from typing import TYPE_CHECKING, NamedTuple
import torch
from torch import Tensor
from config import max_speed, physics_dtype, view_radius, star_view_count, agent_count
from vectors import magnitude
from rotate import rotate_archive
if TYPE_CHECKING:
    from simulation import Simulation

class Archive(NamedTuple):
    observer: Tensor # (..., observer_size)
    boundary: Tensor # (..., 1, boundary_token_size)
    stars: Tensor # (..., star_view_count, star_token_size)
    position: Tensor # (..., 2), where the observer was, absolute; the model only ever uses differences
    time: Tensor # (..., 1), when the observation was taken

def get_star_tokens(sim: Simulation) -> Tensor:
    position = sim.position[:, sim.star_ids] # (worlds, stars, 2), absolute
    charge = sim.charge[:, :, None] # (worlds, stars, 1)
    return torch.cat([position, charge], dim=-1) # (worlds, stars, 3)

def near_stars(sim: Simulation, star_tokens: Tensor, k: int) -> Tensor:
    own_position = sim.position[:, sim.agent_ids] # (worlds, agents, 2)
    offset = star_tokens[:, None, :, :2] - own_position[:, :, None, :] # (worlds, agents, stars, 2)
    charge = star_tokens[:, None, :, 2:].expand(-1, len(sim.agents), -1, -1) # (worlds, agents, stars, 1)
    distance = magnitude(offset, keepdim=True) # (worlds, agents, stars, 1)
    seen = (distance < view_radius).to(physics_dtype) # (worlds, agents, stars, 1), 1 for a star in view
    tokens = torch.cat([offset / view_radius, charge, seen], dim=-1) # (worlds, agents, stars, 4)
    order = distance.argsort(dim=2) # (worlds, agents, stars, 1), nearest first
    tokens = torch.take_along_dim(tokens, order, dim=2) # sorted by distance
    tokens = tokens * tokens[..., -1:] # all zero when out of view
    return tokens[:, :, :k, :] # (worlds, agents, k, 4), the nearest k

def get_observer(sim: Simulation) -> Tensor:
    own_position = sim.position[:, sim.agent_ids] # (worlds, agents, 2)
    velocity = sim.velocity[:, sim.agent_ids] / max_speed # (worlds, agents, 2)
    score = sim.score[:, :, None] / 200 # (worlds, agents, 1)
    blade_position = (sim.position[:, sim.blade_ids] - own_position) / view_radius # (worlds, agents, 2)
    blade_velocity = sim.velocity[:, sim.blade_ids] / max_speed # (worlds, agents, 2)
    return torch.cat([velocity, score, blade_position, blade_velocity], dim=-1) # (worlds, agents, 7)

def get_boundary(sim: Simulation) -> Tensor:
    own_position = sim.position[:, sim.agent_ids] # (worlds, agents, 2)
    center_distance = magnitude(own_position, keepdim=True) # (worlds, agents, 1)
    boundary_distance = sim.world_radius[:, None, None] - center_distance # (worlds, agents, 1)
    outward = own_position / center_distance.clamp(min=1e-12) # (worlds, agents, 2)
    offset = outward * boundary_distance # (worlds, agents, 2)
    seen = (boundary_distance < view_radius).to(physics_dtype) # (worlds, agents, 1), 1 when the boundary is in view
    token = torch.cat([offset / view_radius, seen], dim=-1) * seen # (worlds, agents, 3), all zero when out of view
    return token[:, :, None, :] # (worlds, agents, 1, 3), one token

def observe(sim: Simulation) -> Archive:
    return Archive(
        observer=get_observer(sim),
        boundary=get_boundary(sim),
        stars=near_stars(sim, get_star_tokens(sim), star_view_count),
        position=sim.position[:, sim.agent_ids, :],
        time=sim.time[:, None, :].expand(-1, agent_count, -1).clone()
    )