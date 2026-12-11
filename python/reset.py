import torch
from torch import Tensor
from vectors import get_random_vectors, magnitude
from config import star_radius, blade_radius, max_speed, charge_time, score_decay, star_count, star_value
from simulation import Simulation
from observe import observe

blade_reach = 100 # how far from its owner a blade can start
max_score = star_value * star_count / (charge_time * score_decay) # the score a perfect collector would settle at

def get_star_layout(sim: Simulation) -> Tensor:
    spawn_radius = (sim.world_radius - star_radius)[:, None, None] # (worlds, 1, 1)
    stars = get_random_vectors(sim.world_count, len(sim.stars), scale=spawn_radius) # (c, stars, 2)
    for _ in range(50):
        distance = magnitude(stars[:, :, None] - stars[:, None, :]) # (worlds, stars, stars)
        distance = distance + 1e9 * torch.eye(len(sim.stars)) # ignore each star's distance to itself
        crowded = (distance < 2 * star_radius).any(dim=2).any(dim=1) # (worlds,), worlds with overlapping stars
        if not crowded.any(): break
        again = get_random_vectors(sim.world_count, len(sim.stars), scale=spawn_radius)
        stars = torch.where(crowded[:, None, None], again, stars)
    return stars

def restart(sim: Simulation, chosen: Tensor):
    world = chosen[:, None] # (worlds, 1)
    orb = chosen[:, None, None] # (worlds, 1, 1)
    spawn_radius = (sim.world_radius - star_radius)[:, None, None] # (worlds, 1, 1)
    position = get_random_vectors(sim.world_count, len(sim.orbs), scale=spawn_radius)
    position[:, sim.star_ids] = get_star_layout(sim)
    offset = get_random_vectors(sim.world_count, len(sim.blades), scale=blade_reach) # (worlds, blades, 2)
    blade_position = position[:, sim.owner_ids] + offset
    limit = (sim.world_radius - blade_radius)[:, None, None] # (worlds, 1, 1)
    position[:, sim.blade_ids] = blade_position * (limit / magnitude(blade_position, keepdim=True).clamp(min=limit)) # keep blades inside the boundary
    velocity = get_random_vectors(sim.world_count, len(sim.orbs), scale=max_speed)
    velocity[:, sim.star_ids] = 0
    sim.position = torch.where(orb, position, sim.position)
    sim.velocity = torch.where(orb, velocity, sim.velocity)
    charge = (2 * torch.rand_like(sim.charge)).clamp(max=1) # (worlds, stars), about half full and the rest partly charged
    score = max_score * torch.rand_like(sim.score) # (worlds, agents)
    sim.charge = torch.where(world, charge, sim.charge)
    sim.score = torch.where(world, score, sim.score)
    sim.observation = observe(sim)