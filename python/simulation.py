from __future__ import annotations
import torch
from torch import Tensor
from config import agent_count, brain_size, device, max_speed, physics_dtype, rock_count, star_count, star_radius, time_step, world_radius_max, world_radius_min
from model import BotModel
from orbs import Entity, Orb, Rock, Star, Agent, Blade
from observe import observe
from physics import set_collision, collide, charge, pull, drift, integrate, respawn
from vectors import get_random_vectors, magnitude
from bot import think, act, record

class Simulation:
    def __init__(self, count: int, block_size: int = 10):
        self.count = count
        self.block_size = block_size
        self.device = device
        self.time = torch.zeros(self.count,1,dtype=physics_dtype)
        self.entities: list[Entity] = []
        self.orbs: list[Orb] = []
        self.agents: list[Agent] = []
        self.blades: list[Blade] = []
        self.rocks: list[Rock] = []
        self.stars: list[Star] = []
        self.build()
    def build(self):
        for _ in range(rock_count): Rock(self)
        for _ in range(star_count): Star(self)
        for _ in range(agent_count): Agent(self)
        self.charge = torch.ones(self.count, star_count, dtype=physics_dtype) # (c, stars)
        self.score = torch.zeros(self.count, agent_count, dtype=physics_dtype) # (c, agents)
        self.brain = torch.randint(0,2,(self.count,agent_count,brain_size),dtype=physics_dtype)  # (c, agents, brain_size)
        n = len(self.orbs)
        self.world_radius = torch.empty(self.count, dtype=physics_dtype).uniform_(world_radius_min, world_radius_max) # (c,)
        spawn_radius = (self.world_radius - star_radius)[:, None, None] # (c, 1, 1)
        shape = (self.count, n, 2)
        self.position = get_random_vectors(self.count, n, scale = spawn_radius)
        self.velocity = get_random_vectors(self.count, n, scale = 0.1 * max_speed)
        self.force = torch.zeros(shape, dtype=physics_dtype)
        self.kick = torch.zeros(shape, dtype=physics_dtype)
        self.shift = torch.zeros(shape, dtype=physics_dtype)
        self.radius = self.per_world([o.radius for o in self.orbs])
        self.inv_mass = self.per_world([1 / o.mass for o in self.orbs])
        self.drag = torch.tensor([o.drag for o in self.orbs], dtype=physics_dtype)
        self.rock_ids = torch.tensor([w.orb_index for w in self.rocks],dtype=torch.long)
        self.agent_ids = torch.tensor([a.orb_index for a in self.agents],dtype=torch.long)
        self.star_ids = torch.tensor([b.orb_index for b in self.stars], dtype=torch.long)
        self.blade_ids = torch.tensor([b.orb_index for b in self.blades], dtype=torch.long)
        self.owner_ids = torch.tensor([b.agent.orb_index for b in self.blades], dtype=torch.long)
        self.position[:, self.blade_ids] = self.position[:, self.owner_ids]
        self.velocity[:, self.blade_ids] = 0
        self.velocity[:, self.agent_ids] = 0
        self.velocity[:, self.star_ids] = 0
        mass_factor = self.inv_mass[:, :, None] + self.inv_mass[:, None, :] # (c, n, n)
        collides = ~torch.eye(n, dtype=torch.bool)
        set_collision(collides, self.agent_ids, self.blade_ids, False)
        set_collision(collides, self.star_ids, torch.arange(n), False)
        set_collision(collides, self.star_ids, self.star_ids, True)
        collides.fill_diagonal_(False)
        self.pair_scale = torch.where(collides, 1 / mass_factor, 0)
        self.observation = observe(self)
        self.model = BotModel(self.observation.shape[-1], brain_size)
        self.pilot = torch.full((self.count, agent_count), -1, dtype=torch.long) # (c, agents), -1 means the bot decides
        state_size = self.observation.shape[-1] + brain_size
        self.states = torch.zeros(self.count, agent_count, self.block_size, state_size, dtype=physics_dtype) 
        self.brains = torch.zeros(self.count, agent_count, self.block_size, brain_size, dtype=physics_dtype) 
        self.policies = torch.zeros(self.count, agent_count, self.block_size, brain_size, dtype=physics_dtype) 
        self.rewards = torch.zeros(self.count, agent_count, self.block_size, dtype=physics_dtype)
        self.cursor = 0
    def measure(self):
        self.vector = self.position.unsqueeze(1) - self.position.unsqueeze(2) # (c, n, n, 2), from i to j
        self.distance = magnitude(self.vector) # (c, n, n)
        self.normal = self.vector / self.distance.clamp(min=1e-12).unsqueeze(-1) # (c, n, n, 2)
        self.overlap = self.radius[:, :, None] + self.radius[:, None, :] - self.distance
    def per_world(self, values: list) -> Tensor:
        columns = [torch.as_tensor(v, dtype=physics_dtype, device=device).expand(self.count) for v in values]
        return torch.stack(columns, dim=1) # (c, n)


def step(sim: Simulation):
    state, brain, policy = think(sim)
    act(sim)
    sim.measure()
    collide(sim)
    charge(sim)
    pull(sim)
    drift(sim)
    integrate(sim)
    respawn(sim)
    sim.force.zero_()
    sim.kick.zero_()
    sim.shift.zero_()
    sim.observation = observe(sim)
    sim.time += time_step
    record(sim, state, brain, policy)
