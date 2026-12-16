from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import Tensor
from config import agent_drag, agent_radius, blade_drag, blade_radius, physics_dtype,  \
    rock_drag, star_radius, star_separation_min, star_separation_max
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
        radius = agent_radius * (2 + 4 * torch.rand(sim.world_count, dtype=physics_dtype))
        super().__init__(sim, radius)
        self.sim.rocks.append(self)
        self.drag = rock_drag
        self.mass = 0.005 * self.radius ** 2

class Star(Orb):
    def __init__(self, sim: Simulation):
        spread = (star_separation_max - star_separation_min) * torch.rand(sim.world_count, dtype=physics_dtype)
        super().__init__(sim, (star_separation_min + spread) / 2) # (worlds,), half the distance it keeps from a like star
        self.sim.stars.append(self)
        self.collection_radius = star_radius # how close an agent or blade must come to collect

class Agent(Orb):
    def __init__(self, sim: Simulation):
        super().__init__(sim, agent_radius)
        self.sim.agents.append(self)
        self.drag = agent_drag
        self.blade = Blade(self.sim, self)

class Blade(Orb):
    def __init__(self, sim: Simulation, agent: Agent):
        super().__init__(sim, blade_radius)
        self.sim.blades.append(self)
        self.agent = agent
        self.drag = blade_drag