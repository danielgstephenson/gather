from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import Tensor
from config import *
from vectors import get_random_vectors, magnitude
if TYPE_CHECKING:
    from simulation import Simulation

def set_collision(collides: Tensor, ids_a: Tensor, ids_b: Tensor, value: bool):
    collides[ids_a[:, None], ids_b[None, :]] = value
    collides[ids_b[:, None], ids_a[None, :]] = value

def collide_boundary(sim: Simulation):
    distance = magnitude(sim.position, keepdim=True) # (worlds, orbs, 1)
    normal = sim.position / distance.clamp(min=1e-12) # outward
    overlap = distance + sim.radius[:, :, None] - sim.world_radius[:, None, None] # (worlds, orbs, 1)
    outward_speed = (sim.velocity * normal).sum(-1, keepdim=True).clamp(min=0)
    hit = overlap > 0
    sim.kick -= torch.where(hit, 2 * outward_speed * normal, 0)
    sim.shift -= torch.where(hit, overlap * normal, 0)

def collide(sim: Simulation):
    collide_boundary(sim)
    relative_velocity = sim.velocity.unsqueeze(2) - sim.velocity.unsqueeze(1)
    impact_speed = (relative_velocity * sim.normal).sum(-1).clamp(min=0)
    scale = torch.where(sim.overlap > 0, sim.pair_scale, 0) # (worlds, orbs, orbs)
    impulse = 2 * (impact_speed * scale).unsqueeze(-1) * sim.normal # on j, from i
    shift = (sim.overlap * scale).unsqueeze(-1) * sim.normal
    sim.kick += sim.inv_mass[:, :, None] * impulse.sum(dim=1)
    sim.shift += sim.inv_mass[:, :, None] * shift.sum(dim=1)

def pull(sim: Simulation):
    vector = sim.vector[:, sim.blade_ids, sim.agent_ids]
    sim.force[:, sim.blade_ids, :] += spring_power * vector

def drift(sim: Simulation):
    rock_velocity = sim.velocity[:, sim.rock_ids, :]
    rock_speed = magnitude(rock_velocity, keepdim=True)
    rock_direction = rock_velocity / rock_speed.clamp(min=1e-12)
    rock_force = torch.where(rock_speed > rock_speed_target, 0, rock_direction * 3 * move_power)
    sim.force[:, sim.rock_ids, :] += rock_force

def charge(sim: Simulation):
    reach = sim.collection_radius[:, :, None] + sim.radius[:, None, :] # (worlds, stars, orbs), how close an orb must come
    touch = sim.distance[:, sim.star_ids, :] < reach # (worlds, stars, orbs)
    overlap = touch[:, :, sim.agent_ids] | touch[:, :, sim.blade_ids] # (worlds, stars, agents), by the agent or its blade
    overlap = overlap & sim.is_harvester # an attacker has no effect on a star: it neither collects nor contests it
    full = sim.charge >= 1
    drained = overlap.any(dim=2) & full # (worlds, stars)
    collected = overlap.sum(dim=2) == 1 # (worlds, stars)
    award = overlap & (full & collected).unsqueeze(2) # (worlds, stars, agents)
    sim.score += star_value * award.sum(dim=1) - score_decay * time_step * sim.score # (worlds, agents)
    sim.charge = torch.where(drained, 0, sim.charge + time_step / charge_time).clamp(max=1)

# get_spawn gives every agent the place where it will respawn if it is killed in the next few steps. Each world draws
# many random places and puts them in order: first those that touch no rock or star and are far enough from every
# agent, as they were drawn, and then the rest from the farthest from every agent to the nearest, with those that
# touch a rock or star last. Each agent of the world takes one place from the front of that order, so no two agents
# share a place, and nearly every agent has a good one.
# Output: (worlds, agents, 2)
def get_spawn(sim: Simulation) -> Tensor:
    size = sim.radius[:, sim.agent_ids].max(dim=1).values # (worlds,), the radius of the largest agent
    reach = sim.world_radius - size # (worlds,), touching the boundary
    tries = get_random_vectors(sim.world_count, spawn_tries, scale=reach[:, None, None]) # (worlds, tries, 2), anywhere
    gap = magnitude(tries[:, :, None, :] - sim.position[:, None, sim.agent_ids, :]) # (worlds, tries, agents)
    clearance = gap.min(dim=-1).values # (worlds, tries), the distance from each place to the nearest agent
    ids = torch.cat([sim.rock_ids, sim.star_ids]) # the things an agent should not respawn on
    room = torch.cat([sim.radius[:, sim.rock_ids], sim.collection_radius], dim=1) + size[:, None] # (worlds, things)
    spacing = magnitude(tries[:, :, None, :] - sim.position[:, None, ids, :]) # (worlds, tries, things)
    blocked = (spacing < room[:, None, :]).any(dim=-1) # (worlds, tries), where an agent would touch a rock or a star
    clearance = clearance.masked_fill(blocked, -torch.inf) # such a place comes last
    merit = torch.where(clearance >= spawn_clearance, torch.inf, clearance) # far enough is as good as a place gets
    order = merit.argsort(dim=-1, descending=True, stable=True) # (worlds, tries), the best places first
    place = order[:, :agent_count] # (worlds, agents), one place for each agent
    return tries.gather(1, place[:, :, None].expand(-1, -1, 2))

# respawn sends every agent that was killed at this step to the place kept for it, and says what killed it.
# Output: (worlds, agents, 2), true where it was killed by a harvester's blade, by an attacker's blade
def respawn(sim: Simulation) -> Tensor:
    blade_hit = sim.overlap[:, sim.blade_ids[:, None], sim.agent_ids[None, :]] > 0 # (worlds, blades, agents)
    safe = sim.grace > 0 # (worlds, agents), in its grace period, when it can neither kill nor be killed
    blade_hit = blade_hit & ~safe[:, :, None] & ~safe[:, None, :] # neither the blade's owner nor the agent it touches
    kills = (blade_hit & sim.is_harvester).sum(dim=2) # (worlds, blades)
    sim.score += kill_value * kills * sim.is_attacker
    is_owner = sim.agent_ids[:, None] == sim.agent_ids[None, :] # (blades, agents)
    blade_hit = blade_hit & ~is_owner # (worlds, blades, agents)
    by_harvester = (blade_hit & sim.is_harvester[None, :, None]).any(dim=1) # by the blade of a harvester
    by_attacker = (blade_hit & sim.is_attacker[None, :, None]).any(dim=1) # by the blade of an attacker
    cause = torch.stack([by_harvester, by_attacker], dim=-1) # (worlds, agents, 2), harvester first as everywhere
    dead = cause.any(dim=-1) # (worlds, agents)
    sim.grace = torch.where(dead, grace_steps, (sim.grace - 1).clamp(min=0)) # a new grace period for the dead
    loss = torch.where(sim.is_attacker, attacker_death_cost, 1.0) # (agents,), the share of the score lost on death
    sim.score = torch.where(dead, sim.score * (1 - loss), sim.score)
    spawn = sim.spawn # (worlds, agents, 2), chosen when the bots last thought
    owner = is_owner.long().argmax(dim=1) # (blades,), which agent each blade belongs to
    agent_mask = dead.unsqueeze(-1) # (worlds, agents, 1)
    blade_mask = dead[:, owner].unsqueeze(-1) # (worlds, blades, 1)
    sim.position[:, sim.agent_ids] = torch.where(agent_mask, spawn, sim.position[:, sim.agent_ids])
    sim.velocity[:, sim.agent_ids] = torch.where(agent_mask, 0, sim.velocity[:, sim.agent_ids])
    sim.position[:, sim.blade_ids] = torch.where(blade_mask, spawn[:, owner], sim.position[:, sim.blade_ids])
    sim.velocity[:, sim.blade_ids] = torch.where(blade_mask, 0, sim.velocity[:, sim.blade_ids])
    return cause

# get_penalty gives what is taken from each agent's reward at this step, before it is scaled. For an attacker it is
# the distance to its nearest harvester as a share of how far it can see: 0 beside one, 1 with none in view. For a
# harvester it is nothing. So an attacker is charged for every moment it spends away from the harvesters, and less
# the nearer it is. The score is left alone.
# Output: (worlds, agents)
def get_penalty(sim: Simulation) -> Tensor:
    offset = sim.position[:, sim.attacker_ids, None, :] - sim.position[:, None, sim.harvester_ids, :]
    gap = magnitude(offset).min(dim=-1).values # (worlds, attackers), offset being (worlds, attackers, harvesters, 2)
    penalty = torch.zeros_like(sim.score)
    penalty[:, sim.is_attacker] = (gap / view_radius).clamp(max=1)
    return penalty

def integrate(sim: Simulation):
    dt = time_step
    inv_mass = sim.inv_mass[:, :, None]
    drag = sim.drag[None, :, None] 
    sim.velocity += sim.kick + sim.force*inv_mass*dt
    sim.velocity *= (1 - drag * dt)
    speed = magnitude(sim.velocity, keepdim=True)
    sim.velocity *= (max_speed / speed.clamp(min=max_speed))
    sim.position += sim.shift + sim.velocity*dt
