from __future__ import annotations
import torch
from torch import Tensor
from config import agent_count, device, max_speed, physics_dtype, rock_count, star_count, \
    star_radius, time_step, world_radius_max, world_radius_min, action_tensor, \
    observer_size, star_token_size, boundary_token_size, action_count
from model import Bot
from orbs import Entity, Orb, Rock, Star, Agent, Blade
from observe import Archive, observe
from physics import set_collision, collide, charge, pull, drift, integrate, respawn
from remember import get_empty_memory, remember, get_recent1, get_slot
from vectors import get_random_vectors, magnitude
from bot import act

# Names are singular when indexed only by world and orb, and plural or collective when they also span time.
# Plural for lists of indices like agent_ids, star_ids, blade_ids.

class Simulation:
    def __init__(self, world_count: int, block_size: int = 10):
        self.world_count = world_count
        self.block_size = block_size
        self.device = device
        self.time = torch.zeros(self.world_count,1,dtype=physics_dtype)
        self.entities: list[Entity] = []
        self.orbs: list[Orb] = []
        self.agents: list[Agent] = []
        self.blades: list[Blade] = []
        self.rocks: list[Rock] = []
        self.stars: list[Star] = []
        self.noise = 0.2 # share of random bot actions
        self.hold = 50 # steps a random action is held, one second
        self.build()
    def build(self):
        self.create_orbs()
        self.label_orbs()
        self.set_properties()
        self.setup_collisions()
        self.place_orbs()
        self.set_game_state()
        self.setup_model()
    def create_orbs(self):
        for _ in range(rock_count): Rock(self)
        for _ in range(star_count): Star(self)
        for _ in range(agent_count): Agent(self)
        self.rock_ids = torch.tensor([w.orb_index for w in self.rocks],dtype=torch.long)
        self.agent_ids = torch.tensor([a.orb_index for a in self.agents],dtype=torch.long)
        self.star_ids = torch.tensor([b.orb_index for b in self.stars], dtype=torch.long)
        self.blade_ids = torch.tensor([b.orb_index for b in self.blades], dtype=torch.long)
        self.owner_ids = torch.tensor([b.agent.orb_index for b in self.blades], dtype=torch.long)
    def label_orbs(self):
        self.is_self = torch.eye(agent_count, dtype=torch.bool) # (agents, agents), an agent does not see itself as another agent
        self.is_own_blade = self.owner_ids[None, :] == self.agent_ids[:, None] # (agents, blades), each agent's own blade
    def set_properties(self):
        self.radius = self.per_world([o.radius for o in self.orbs]) # (worlds, orbs)
        self.inv_mass = self.per_world([1 / o.mass for o in self.orbs]) # (worlds, orbs)
        self.drag = torch.tensor([o.drag for o in self.orbs], dtype=physics_dtype) # (orbs,)
    def setup_collisions(self):
        n = len(self.orbs)
        mass_factor = self.inv_mass[:, :, None] + self.inv_mass[:, None, :] # (worlds, orbs, orbs)
        collides = ~torch.eye(n, dtype=torch.bool)
        set_collision(collides, self.agent_ids, self.blade_ids, False)
        set_collision(collides, self.star_ids, torch.arange(n), False)
        set_collision(collides, self.star_ids, self.star_ids, True)
        collides.fill_diagonal_(False)
        self.pair_scale = torch.where(collides, 1 / mass_factor, 0)
    def place_orbs(self):
        n = len(self.orbs)
        shape = (self.world_count, n, 2)
        self.world_radius = torch.empty(self.world_count, dtype=physics_dtype).uniform_(world_radius_min, world_radius_max) # (worlds,)
        spawn_radius = (self.world_radius - star_radius)[:, None, None] # (worlds, 1, 1)
        self.position = get_random_vectors(self.world_count, n, scale = spawn_radius)
        self.velocity = get_random_vectors(self.world_count, n, scale = 0.1 * max_speed)
        self.position[:, self.blade_ids] = self.position[:, self.owner_ids]
        self.velocity[:, self.blade_ids] = 0
        self.velocity[:, self.agent_ids] = 0
        self.velocity[:, self.star_ids] = 0
        self.force = torch.zeros(shape, dtype=physics_dtype)
        self.kick = torch.zeros(shape, dtype=physics_dtype)
        self.shift = torch.zeros(shape, dtype=physics_dtype)
    def set_game_state(self):
        self.charge = torch.ones(self.world_count, star_count, dtype=physics_dtype) # (worlds, stars)
        self.score = torch.zeros(self.world_count, agent_count, dtype=physics_dtype) # (worlds, agents)
        self.pilot = torch.full((self.world_count, agent_count), -1, dtype=torch.long) # (worlds, agents), -1 means the bot decides
        self.wander = torch.zeros(self.world_count, agent_count, dtype=torch.bool) # (worlds, agents)
        self.random_action = torch.randint(0, action_count, self.wander.shape)
    def setup_model(self):
        self.observation = observe(self) # each field is (worlds, agents, ...)
        sizes = (self.observation.observer.shape[-1], self.observation.stars.shape[-1], self.observation.boundary.shape[-1])
        assert sizes == (observer_size, star_token_size, boundary_token_size), sizes # config must agree with what observe produces
        self.model = Bot()
        self.archive = Archive(
            observer=self.get_buffer(self.observation.observer), # (worlds, agents, block_size, 7)
            boundary=self.get_buffer(self.observation.boundary), # (worlds, agents, block_size, 1, 3)
            stars=self.get_buffer(self.observation.stars), # (worlds, agents, block_size, star_view_count, 4)
            position=self.get_buffer(self.observation.position), # (worlds, agents, block_size, 2)
            time=self.get_buffer(self.observation.time) # (worlds, agents, block_size, 1)
        )
        self.rewards = torch.zeros(self.world_count, agent_count, self.block_size, dtype=physics_dtype) # the reward at each step
        self.values = torch.zeros(self.world_count, agent_count, self.block_size, dtype=physics_dtype) # the acting model's value at each step
        self.thrust = torch.zeros(2) # the sum of the thrusts the model has chosen since this was last cleared
        self.cursor = 0
        self.step_count = 0 # steps taken since the simulation was built
        self.memory1 = get_empty_memory(self) # level 1, a summary of each tick
        self.memory2 = get_empty_memory(self) # level 2, a summary of level 1 over the past few ticks
    def get_buffer(self, value: Tensor) -> Tensor:
        shape = (self.world_count, agent_count, self.block_size, *value.shape[2:]) # the value's shape, with a block dimension after agents
        return torch.zeros(shape, dtype=physics_dtype)
    def measure(self):
        self.vector = self.position.unsqueeze(1) - self.position.unsqueeze(2) # (worlds, orbs, orbs, 2), from i to j
        self.distance = magnitude(self.vector) # (worlds, orbs, orbs)
        self.normal = self.vector / self.distance.clamp(min=1e-12).unsqueeze(-1) # (worlds, orbs, orbs, 2)
        self.overlap = self.radius[:, :, None] + self.radius[:, None, :] - self.distance
    def per_world(self, values: list) -> Tensor:
        columns = [torch.as_tensor(v, dtype=physics_dtype, device=device).expand(self.world_count) for v in values]
        return torch.stack(columns, dim=1) # (worlds, n)

def record(sim: Simulation, observation: Archive, reward: Tensor, value: Tensor):
    for buffer, field in zip(sim.archive, observation):
        buffer[:, :, sim.cursor] = field
    sim.rewards[:, :, sim.cursor] = reward # (worlds, agents), the change in score over the step
    sim.values[:, :, sim.cursor] = value # (worlds, agents), the value the action was chosen under
    sim.cursor = (sim.cursor + 1) % sim.block_size

def step(sim: Simulation):
    observation = sim.observation
    score = sim.score.clone() # (worlds, agents), before the step
    bag1 = get_recent1(sim, get_slot(sim.step_count)) # the memories written before this step
    action, value, summary1 = sim.model.think(sim.observation, bag1)
    sim.thrust += action_tensor[action].sum(dim=(0, 1)) # before any random action replaces the choice
    remember(sim, summary1)
    act(sim, action)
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
    sim.time += time_step
    sim.step_count += 1
    sim.observation = observe(sim)
    reward = (sim.score - score) / time_step
    record(sim, observation, reward, value)
