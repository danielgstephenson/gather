from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import Tensor
from config import *
if TYPE_CHECKING:
    from simulation import Simulation

class Entity:
    def __init__(self, sim: Simulation):
        self.sim = sim
        self.index = len(sim.entities)
        sim.entities.append(self)

class Orb(Entity):
    def __init__(self, sim: Simulation, radius: float | Tensor):
        super().__init__(sim)
        self.role = 'orb'
        self.orb_index = len(sim.orbs)
        self.sim.orbs.append(self)
        self.radius = radius
        self.mass: float | Tensor = 1
        self.drag = 0
    @property
    def position(self) -> Tensor: 
        return self.sim.position[:, self.orb_index]
    @position.setter
    def position(self, value: Tensor):
        self.sim.position[:, self.orb_index] = value
    @property
    def velocity(self) -> Tensor:
        return self.sim.velocity[:, self.orb_index]
    @velocity.setter
    def velocity(self, value: Tensor):
        self.sim.velocity[:, self.orb_index] = value
    @property
    def force(self) -> Tensor:
        return self.sim.force[:, self.orb_index]
    @force.setter
    def force(self, value: Tensor):
        self.sim.force[:, self.orb_index] = value
    @property
    def kick(self) -> Tensor:
        return self.sim.kick[:, self.orb_index]
    @kick.setter
    def kick(self, value: Tensor):
        self.sim.kick[:, self.orb_index] = value
    @property
    def shift(self) -> Tensor:
        return self.sim.shift[:, self.orb_index]
    @shift.setter
    def shift(self, value: Tensor):
        self.sim.shift[:, self.orb_index] = value


class Rock(Orb):
    def __init__(self, sim: Simulation):
        r = min_rock_radius
        dr = max_rock_radius - min_rock_radius
        radius = r + dr * torch.rand(sim.world_count, dtype=physics_dtype)
        super().__init__(sim, radius)
        self.role = 'rock'
        self.sim.rocks.append(self)
        self.drag = rock_drag
        self.mass = 0.005 * self.radius ** 2

class Hazard(Orb):
    def __init__(self, sim: Simulation):
        super().__init__(sim, hazard_radius)
        self.role = 'hazard'
        self.sim.hazards.append(self)
        self.drag = hazard_drag
        self.mass = 1

class Star(Orb):
    def __init__(self, sim: Simulation):
        spread = (star_separation_max - star_separation_min) * torch.rand(sim.world_count, dtype=physics_dtype)
        super().__init__(sim, (star_separation_min + spread) / 2) # (worlds,)
        self.role = 'star'
        self.sim.stars.append(self)
        self.collection_radius = star_radius # how close an agent or blade must come to collect

class Agent(Orb):
    def __init__(self, sim: Simulation, radius: float, blade_radius: float):
        super().__init__(sim, radius)
        self.role = 'agent'
        self.goal = 'none'
        self.sim.agents.append(self)
        self.drag = agent_drag
        self.blade = Blade(self.sim, self, blade_radius)

class Harvester(Agent):
    def __init__(self, sim: Simulation):
        super().__init__(sim, harvester_radius, harvester_blade_radius)
        self.sim.harvesters.append(self)
        self.goal = 'harvest'

class Attacker(Agent):
    def __init__(self, sim: Simulation):
        super().__init__(sim,attacker_radius, attacker_blade_radius)
        self.sim.attackers.append(self)
        self.goal = 'attack'

class Blade(Orb):
    def __init__(self, sim: Simulation, agent: Agent, radius: float):
        super().__init__(sim, radius)
        self.sim.blades.append(self)
        self.role = 'blade'
        self.agent = agent
        self.drag = blade_drag