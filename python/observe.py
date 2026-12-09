from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import Tensor
from config import max_speed, physics_dtype
from vectors import magnitude, saturate
if TYPE_CHECKING:
    from simulation import Simulation

def observe(sim: Simulation)-> Tensor:
    sim.measure()
    constant = torch.ones(sim.count, len(sim.agents), 1, dtype=physics_dtype)
    own_velocity = sim.velocity[:, sim.agent_ids, :] / max_speed # (c, agents, 2)
    own_blade_position = sim.vector[:, sim.agent_ids, sim.blade_ids, :] # (c, agents, 2)
    own_blade_velocity = sim.velocity[:, sim.blade_ids, :] / max_speed # (c, agents, 2)
    k = 3
    star_distance = sim.distance[:, sim.agent_ids[:, None], sim.star_ids[None, :]] # (c, agents, stars)
    nearest_stars = star_distance.topk(k, dim=2, largest=False).indices # (c, agents, k), nearest first
    star_positions = sim.vector[:, sim.agent_ids[:, None], sim.star_ids[None, :]] # (c, agents, stars, 2), relative to the agent
    near_star_positions = torch.take_along_dim(star_positions, nearest_stars[:, :, :, None], dim=2) # (c, agents, k, 2)
    near_star_charges = torch.take_along_dim(sim.charge[:, None, :], nearest_stars, dim=2) # (c, agents, k)
    own_position = sim.position[:, sim.agent_ids, :] # (c, agents, 2)
    dist_to_center = magnitude(own_position, keepdim=True) # (c, agents, 1)
    world_radius = sim.world_radius[:, None, None] # (c, 1, 1)
    to_boundary = own_position / dist_to_center.clamp(min=1e-12) * (world_radius - dist_to_center) # (c, agents, 2)
    score = sim.score[:, :, None] # (c, agents, 1)
    parts = [
        constant,
        score / 200,
        saturate(to_boundary, 300),
        own_velocity,
        saturate(own_blade_position, 100),
        own_blade_velocity,
        saturate(near_star_positions, 300),
        near_star_charges
    ]
    return torch.cat([part.flatten(start_dim=2) for part in parts], dim=2)