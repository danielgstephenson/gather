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
    hazards: Tensor # (..., hazard_view_count, hazard_token_size)
    harvesters: Tensor # (..., harvester_view_count, other_agent_token_size), the other harvesters
    attackers: Tensor # (..., attacker_view_count, other_agent_token_size), the other attackers
    position: Tensor # (..., 2), where the observer was, absolute; the model only ever uses differences
    time: Tensor # (..., 1), when the observation was taken

def observer_tokens(sim: Simulation) -> Tensor:
    own_position = sim.position[:, sim.agent_ids] # (worlds, agents, 2)
    velocity = sim.velocity[:, sim.agent_ids] / max_speed # (worlds, agents, 2)
    score = score_scale * sim.score[:, :, None] # (worlds, agents, 1)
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

def near_hazard_tokens(sim: Simulation, k: int) -> Tensor:
    own_position = sim.position[:, sim.agent_ids] # (worlds, agents, 2)
    offset = sim.position[:, None, sim.hazard_ids] - own_position[:, :, None, :] # (worlds, agents, hazards, 2)
    shape = offset.shape[:3] # (worlds, agents, hazards)
    velocity = sim.velocity[:, None, sim.hazard_ids].expand(*shape, 2) / max_speed # as many as the offsets
    radius = sim.radius[:, None, sim.hazard_ids, None] # (worlds, 1, hazards, 1)
    distance = magnitude(offset, keepdim=True) - radius # (worlds, agents, hazards, 1), to the hazard's edge
    seen = (distance < view_radius).to(physics_dtype) # (worlds, agents, hazards, 1), 1 with any part in view
    tokens = torch.cat([offset / view_radius, velocity, seen], dim=-1) # (worlds, agents, hazards, 5)
    order = distance.argsort(dim=2) # (worlds, agents, hazards, 1), nearest edge first
    tokens = torch.take_along_dim(tokens, order, dim=2) # sorted by distance
    tokens = tokens * tokens[..., -1:] # all zero when out of view
    tokens = tokens[:, :, :k, :] # the nearest k, or every hazard if there are fewer
    spare = torch.zeros(*tokens.shape[:2], k - tokens.shape[2], tokens.shape[3], dtype=physics_dtype) # hidden tokens
    return torch.cat([tokens, spare], dim=2) # (worlds, agents, k, 5)

# One token for each other agent of one kind together with its blade, both measured from the observer.
# The token is shown when any part of the other agent or of its blade is in view, and then all of it is shown.
# Inputs: kind (agents,), true for the agents of that kind, and k, how many tokens to give
def near_other_agent_tokens(sim: Simulation, kind: Tensor, k: int) -> Tensor:
    own_position = sim.position[:, sim.agent_ids] # (worlds, agents, 2)
    agent_ids, blade_ids = sim.agent_ids[kind], sim.blade_ids[kind] # (others,), that kind and their blades
    def get_offset(ids: Tensor) -> Tensor: # (worlds, observers, others, 2), from each observer to each other's orb
        return sim.position[:, None, ids] - own_position[:, :, None, :]
    def get_velocity(ids: Tensor) -> Tensor: # (worlds, observers, others, 2)
        return sim.velocity[:, None, ids].expand(-1, agent_count, -1, -1) / max_speed
    offset, blade_offset = get_offset(agent_ids), get_offset(blade_ids)
    radius, blade_radius = sim.radius[:, None, agent_ids, None], sim.radius[:, None, blade_ids, None]
    distance = magnitude(offset, keepdim=True) - radius # (worlds, observers, others, 1), to the other's edge
    blade_distance = magnitude(blade_offset, keepdim=True) - blade_radius # to the edge of its blade
    distance = torch.minimum(distance, blade_distance) # to whichever of the two is nearer
    distance = distance.masked_fill(sim.is_self[None, :, kind, None], float('inf')) # not its own other
    seen = (distance < view_radius).to(physics_dtype) # (worlds, observers, others, 1), 1 with any part in view
    velocity, blade_velocity = get_velocity(agent_ids), get_velocity(blade_ids)
    vectors = [offset / view_radius, velocity, blade_offset / view_radius, blade_velocity]
    tokens = torch.cat([*vectors, seen], dim=-1) # (worlds, observers, others, 9)
    order = distance.argsort(dim=2) # (worlds, observers, others, 1), nearest edge first, the observer itself last
    tokens = torch.take_along_dim(tokens, order, dim=2) # sorted by distance
    tokens = tokens * tokens[..., -1:] # all zero when out of view
    tokens = tokens[:, :, :k, :] # the nearest k, or every agent of that kind if there are fewer
    spare = torch.zeros(*tokens.shape[:2], k - tokens.shape[2], tokens.shape[3], dtype=physics_dtype) # hidden tokens
    return torch.cat([tokens, spare], dim=2) # (worlds, agents, k, 9)

def select(archive: Archive, kind: Tensor) -> Archive: # the observations of one kind of agent, kind being (agents,)
    return Archive(*(field[:, kind] for field in archive)) # each field is (worlds, agents, ...)

def observe(sim: Simulation) -> Archive:
    return Archive(
        observer=observer_tokens(sim),
        boundary=boundary_tokens(sim),
        stars=near_star_tokens(sim, star_tokens(sim), star_view_count),
        rocks=near_rock_tokens(sim, rock_view_count),
        hazards=near_hazard_tokens(sim, hazard_view_count),
        harvesters=near_other_agent_tokens(sim, sim.is_harvester, harvester_view_count),
        attackers=near_other_agent_tokens(sim, sim.is_attacker, attacker_view_count),
        position=sim.position[:, sim.agent_ids, :],
        time=sim.time[:, None, :].expand(-1, agent_count, -1).clone()
    )
