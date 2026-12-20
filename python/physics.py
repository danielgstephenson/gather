from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import Tensor
from config import *
from vectors import magnitude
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

# respawn sends every agent that was killed at this step to the far wall, and says what killed it.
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
    sim.score = torch.where(dead, 0, sim.score)    
    position = sim.position[:, sim.agent_ids] # (worlds, agents, 2)
    direction = position / magnitude(position, keepdim=True).clamp(min=1e-12) # (worlds, agents, 2), outward
    reach = sim.world_radius[:, None] - sim.radius[:, sim.agent_ids] # (worlds, agents), touching the boundary
    spawn = -reach[:, :, None] * direction # (worlds, agents, 2), against the wall on the far side of the centre
    owner = is_owner.long().argmax(dim=1) # (blades,), which agent each blade belongs to
    agent_mask = dead.unsqueeze(-1) # (worlds, agents, 1)
    blade_mask = dead[:, owner].unsqueeze(-1) # (worlds, blades, 1)
    sim.position[:, sim.agent_ids] = torch.where(agent_mask, spawn, sim.position[:, sim.agent_ids])
    sim.velocity[:, sim.agent_ids] = torch.where(agent_mask, 0, sim.velocity[:, sim.agent_ids])
    sim.position[:, sim.blade_ids] = torch.where(blade_mask, spawn[:, owner], sim.position[:, sim.blade_ids])
    sim.velocity[:, sim.blade_ids] = torch.where(blade_mask, 0, sim.velocity[:, sim.blade_ids])
    return cause

def integrate(sim: Simulation):
    dt = time_step
    inv_mass = sim.inv_mass[:, :, None]
    drag = sim.drag[None, :, None] 
    sim.velocity += sim.kick + sim.force*inv_mass*dt
    sim.velocity *= (1 - drag * dt)
    speed = magnitude(sim.velocity, keepdim=True)
    sim.velocity *= (max_speed / speed.clamp(min=max_speed))
    sim.position += sim.shift + sim.velocity*dt
