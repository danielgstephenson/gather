import torch
from torch import Tensor
from vectors import get_random_vectors, magnitude
from config import star_radius, blade_radius, charge_time, score_decay, \
    star_count, star_value, \
    view_radius, agent_radius, move_power, agent_drag, action_count
from simulation import Simulation
from observe import observe

blade_reach = 100 # how far from its owner a blade can start
near_star_share = 0.0 # share of resets that start the agent within view of a star

def reset(sim: Simulation, chosen: Tensor):
    world = chosen[:, None] # (worlds, 1)
    orb = chosen[:, None, None] # (worlds, 1, 1)
    spawn_radius = (sim.world_radius - star_radius)[:, None, None] # (worlds, 1, 1)
    position = get_random_vectors(sim.world_count, len(sim.orbs), scale=spawn_radius)
    star_limit = (sim.world_radius[:, None] - sim.radius[:, sim.star_ids])[:, :, None] # (worlds, stars, 1), clear of the boundary
    position[:, sim.star_ids] = get_random_vectors(sim.world_count, len(sim.stars), scale=star_limit)
    home_star = torch.randint(len(sim.stars), (sim.world_count, len(sim.agents))) # (worlds, agents), the star each agent may start near
    home = position[:, sim.star_ids][torch.arange(sim.world_count)[:, None], home_star] # (worlds, agents, 2)
    nearby = home + get_random_vectors(sim.world_count, len(sim.agents), scale=view_radius) # (worlds, agents, 2), within view of that star
    agent_limit = (sim.world_radius - agent_radius)[:, None, None] # (worlds, 1, 1)
    nearby = nearby * (agent_limit / magnitude(nearby, keepdim=True).clamp(min=agent_limit)) # keep agents inside the boundary
    near = torch.rand(sim.world_count, len(sim.agents), 1) < near_star_share # (worlds, agents, 1)
    position[:, sim.agent_ids] = torch.where(near, nearby, position[:, sim.agent_ids])
    offset = get_random_vectors(sim.world_count, len(sim.blades), scale=blade_reach) # (worlds, blades, 2)
    blade_position = position[:, sim.agent_ids] + offset
    limit = (sim.world_radius - blade_radius)[:, None, None] # (worlds, 1, 1)
    position[:, sim.blade_ids] = blade_position * (limit / magnitude(blade_position, keepdim=True).clamp(min=limit)) # keep blades inside the boundary
    velocity = get_random_vectors(sim.world_count, len(sim.orbs), scale=move_power/agent_drag)
    velocity[:, sim.star_ids] = 0
    sim.position = torch.where(orb, position, sim.position)
    sim.velocity = torch.where(orb, velocity, sim.velocity)
    charge = (2 * torch.rand_like(sim.charge)).clamp(max=1) # (worlds, stars), about half full and the rest partly charged
    score = torch.zeros_like(sim.score) # (worlds, agents)
    sim.charge = torch.where(world, charge, sim.charge)
    sim.score = torch.where(world, score, sim.score)
    random_action = torch.randint(0, action_count, sim.action.shape) # (worlds, agents), as if chosen some time ago
    sim.action = torch.where(world, random_action, sim.action)
    sim.memory1.clear(chosen)
    sim.memory2.clear(chosen)
    sim.time[chosen] = 0
    sim.observation = observe(sim)