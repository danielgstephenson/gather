from __future__ import annotations
from concurrent.futures import Executor, Future
import torch
from torch import Tensor
from config import *
from bot import Bot
from equivariance import Bundle
from orb import Attacker, Entity, Harvester, Orb, Rock, Star, Agent, Blade
from observe import Archive, observe, select
from physics import set_collision, collide, charge, pull, drift, integrate, respawn, get_spawn, get_penalty
from memory import Bag, Ring, remember, get_bags
from vectors import get_random_vectors, magnitude
from choose import choose, push

# Names are singular when indexed only by world and orb, and plural or collective when they also span time.
# Plural for lists of indices like agent_ids, star_ids, blade_ids.

class Simulation:
    def __init__(self, world_count: int, block_size: int = 10):
        self.world_count = world_count
        self.block_size = block_size
        self.device = device
        self.step_count = 0 # steps taken since the simulation was built
        self.entities: list[Entity] = []
        self.orbs: list[Orb] = []
        self.agents: list[Agent] = []
        self.harvesters: list[Harvester] = []
        self.attackers: list[Attacker] = []
        self.blades: list[Blade] = []
        self.rocks: list[Rock] = []
        self.stars: list[Star] = []
        self.action_noise = action_noise # share of the bot's choices that are made at random
        self.hold_time = hold_time # the mean time an action stays in force (in seconds)
        self.worker: Executor | None = None # where the bots think. With none, they think within the step
        self.advance = advance # what moves the world on by a step. The game may put a compiled copy here
        self.thought: Thought | Future[Thought] | None = None # what the bots last thought, or are still thinking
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
        for _ in range(harvester_count): Harvester(self)
        for _ in range(attacker_count): Attacker(self)
        self.rock_ids = torch.tensor([w.orb_index for w in self.rocks],dtype=torch.long)
        self.agent_ids = torch.tensor([a.orb_index for a in self.agents],dtype=torch.long)
        self.harvester_ids = torch.tensor([a.orb_index for a in self.harvesters],dtype=torch.long)
        self.attacker_ids = torch.tensor([a.orb_index for a in self.attackers],dtype=torch.long) 
        self.star_ids = torch.tensor([b.orb_index for b in self.stars],dtype=torch.long)
        self.blade_ids = torch.tensor([b.orb_index for b in self.blades],dtype=torch.long)
    def label_orbs(self):
        self.is_self = torch.eye(agent_count, dtype=torch.bool) # (agents, agents), an agent does not see itself as another agent
        self.is_harvester = torch.tensor([isinstance(a, Harvester) for a in self.agents]) # (agents,)
        self.is_attacker = torch.tensor([isinstance(a, Attacker) for a in self.agents]) # (agents,)
    def set_properties(self):
        self.radius = self.per_world([o.radius for o in self.orbs]) # (worlds, orbs)
        self.inv_mass = self.per_world([1 / o.mass for o in self.orbs]) # (worlds, orbs)
        self.drag = torch.tensor([o.drag for o in self.orbs], dtype=physics_dtype) # (orbs,)
        self.collection_radius = self.per_world([s.collection_radius for s in self.stars]) # (worlds, stars)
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
        self.position[:, self.blade_ids] = self.position[:, self.agent_ids]
        self.velocity[:, self.blade_ids] = 0
        self.velocity[:, self.agent_ids] = 0
        self.velocity[:, self.star_ids] = 0
        self.force = torch.zeros(shape, dtype=physics_dtype)
        self.kick = torch.zeros(shape, dtype=physics_dtype)
        self.shift = torch.zeros(shape, dtype=physics_dtype)
    def set_game_state(self):
        self.charge = torch.ones(self.world_count, star_count, dtype=physics_dtype) # (worlds, stars)
        self.score = torch.zeros(self.world_count, agent_count, dtype=physics_dtype) # (worlds, agents)
        self.grace = torch.zeros(self.world_count, agent_count, dtype=torch.long) # (worlds, agents), steps of grace left
        self.spawn = torch.zeros(self.world_count, agent_count, 2, dtype=physics_dtype) # where each agent would respawn
        self.pilot = torch.full((self.world_count, agent_count), -1, dtype=torch.long) # (worlds, agents), -1 means the bot decides
        self.action = torch.zeros(self.world_count, agent_count, dtype=torch.long) # (worlds, agents), the action in force
        shape = (self.world_count, agent_count, 2)
        self.gradient = torch.zeros(shape, dtype=physics_dtype) # each bot's value gradient when it last thought
    def setup_model(self):
        self.observation = observe(self) # each field is (worlds, agents, ...)
        observation = self.observation
        tokens = observation[:-2] # every field but the position and the time
        sizes = tuple(field.shape[-1] for field in tokens) # in the order of the archive's fields
        expected = (observer_token_size, boundary_token_size, star_token_size, rock_token_size)
        expected = (*expected, other_agent_token_size, other_agent_token_size)
        assert sizes == expected, sizes # config must agree with what observe produces
        self.harvester_model = Bot() # steers the harvesters
        self.attacker_model = Bot() # steers the attackers
        self.archive = Archive(
            observer=self.get_buffer(self.observation.observer), # (worlds, agents, block_size, 7)
            boundary=self.get_buffer(self.observation.boundary), # (worlds, agents, block_size, 1, 3)
            stars=self.get_buffer(self.observation.stars), # (worlds, agents, block_size, star_view_count, 4)
            rocks=self.get_buffer(self.observation.rocks), # (worlds, agents, block_size, rock_view_count, 6)
            harvesters=self.get_buffer(self.observation.harvesters), # (..., harvester_view_count, 9)
            attackers=self.get_buffer(self.observation.attackers), # (..., attacker_view_count, 9)
            position=self.get_buffer(self.observation.position), # (worlds, agents, block_size, 2)
            time=self.get_buffer(self.observation.time) # (worlds, agents, block_size, 1)
        )
        self.rewards = torch.zeros(self.world_count, agent_count, self.block_size, dtype=physics_dtype) # the reward at each step
        self.opportunities = torch.zeros(self.world_count, agent_count, self.block_size, dtype=torch.bool) # whether the bot could choose
        self.actions = torch.zeros(self.world_count, agent_count, self.block_size, dtype=torch.long) # the action in force at each step
        shape = (self.world_count, agent_count, self.block_size, 2)
        self.deaths = torch.zeros(shape, dtype=torch.bool) # if it died: by a harvester, by an attacker
        self.cursor = 0
        counts = (self.harvester_model.scalar_count, self.harvester_model.vector_count) # what a summary holds
        self.memories1 = Ring(self.world_count, *counts, ring_stride1) # a level 1 token at every tick
        self.memories2 = Ring(self.world_count, *counts, ring_stride2) # a level 2 token at every window_width ticks
    def get_buffer(self, value: Tensor) -> Tensor:
        shape = (self.world_count, agent_count, self.block_size, *value.shape[2:]) # the value's shape, with a block dimension after agents
        return torch.zeros(shape, dtype=value.dtype)
    def measure(self):
        self.vector = self.position.unsqueeze(1) - self.position.unsqueeze(2) # (worlds, orbs, orbs, 2), from i to j
        self.distance = magnitude(self.vector) # (worlds, orbs, orbs)
        self.normal = self.vector / self.distance.clamp(min=1e-12).unsqueeze(-1) # (worlds, orbs, orbs, 2)
        self.overlap = self.radius[:, :, None] + self.radius[:, None, :] - self.distance
    def per_world(self, values: list) -> Tensor:
        columns = [torch.as_tensor(v, dtype=physics_dtype, device=device).expand(self.world_count) for v in values]
        return torch.stack(columns, dim=1) # (worlds, n)

def record(sim: Simulation, observation: Archive, reward: Tensor, cause: Tensor):
    sim.actions[:, :, sim.cursor] = sim.action # (worlds, agents), the action in force during this step
    for buffer, field in zip(sim.archive, observation):
        buffer[:, :, sim.cursor] = field
    sim.rewards[:, :, sim.cursor] = reward # (worlds, agents), the change in score over the step, less the penalty
    sim.deaths[:, :, sim.cursor] = cause # (worlds, agents, 2), whether the bot was killed at this step, and by what
    sim.cursor = (sim.cursor + 1) % sim.block_size

# The bots think in three parts, so that the thinking itself can run while the physics goes on.
#   gather: at the first step of a cycle, what each kind of agent observes and may look back on
#   ponder: the thinking, each kind with its own model. It reads and changes nothing in the simulation
#   settle: think_delay steps later, what the thinking gave is kept, and the choices are ready to take effect
Insight = tuple[Archive, Bag, Bag] # what one kind of agent thinks from
Thought = list[tuple[Tensor, Bundle, Bundle, Tensor]] # for each kind: its choices, two tokens and its gradients

def get_kinds(sim: Simulation) -> tuple[Tensor, Tensor]: # (agents,) each, in the order of the models
    return sim.is_harvester, sim.is_attacker

def gather(sim: Simulation) -> list[Insight]:
    return [(select(sim.observation, kind), *get_bags(sim, kind)) for kind in get_kinds(sim)]

def ponder(models: tuple[Bot, Bot], insights: list[Insight]) -> Thought:
    return [model.think(*insight) for model, insight in zip(models, insights)]

def settle(sim: Simulation) -> Tensor:
    thought = sim.thought.result() if isinstance(sim.thought, Future) else sim.thought # waiting if it is not done
    assert thought is not None
    began = sim.step_count - think_delay # the step the thinking began at, which the observation is still of
    choice = torch.zeros_like(sim.action) # (worlds, agents)
    for kind, (chosen, token1, token2, gradient) in zip(get_kinds(sim), thought):
        choice[:, kind] = chosen
        sim.gradient[:, kind] = gradient
        remember(sim, token1, token2, kind, began) # as the memories would be had the thinking taken no time
    return choice

# advance moves the world on by one step. It says which agents were killed and by what, and gives each its reward.
# It is all the physics and nothing else, in one piece, so that it can be compiled as a whole.
# Output: (worlds, agents, 2), (worlds, agents)
def advance(sim: Simulation) -> tuple[Tensor, Tensor]:
    score = sim.score.clone() # (worlds, agents), before the step
    push(sim)
    sim.measure()
    collide(sim)
    charge(sim)
    pull(sim)
    drift(sim)
    integrate(sim)
    cause = respawn(sim)
    sim.force.zero_()
    sim.kick.zero_()
    sim.shift.zero_()
    reward = reward_scale * ((sim.score - score) / time_step - distance_penalty * get_penalty(sim)) # (worlds, agents)
    return cause, reward

def step(sim: Simulation):
    observation = sim.observation
    place = sim.step_count % choice_stride # where this step is in the tick cycle
    if place == choice_stride // 2: # halfway between two thoughts, when the step has the least else to do
        sim.spawn = get_spawn(sim) # where each agent respawns if it is killed in the cycle of steps that follows
    if place == 0: # the bots begin to think
        models = (sim.harvester_model, sim.attacker_model)
        sim.thought = sim.worker.submit(ponder, models, gather(sim)) if sim.worker else ponder(models, gather(sim))
    if place == think_delay: # what they thought takes effect, for the bots that get to choose
        opportunity = choose(sim, settle(sim)) # (worlds, agents)
        sim.opportunities[:, :, sim.cursor - think_delay] = opportunity # kept with the step the thinking began at
    cause, reward = sim.advance(sim) # (worlds, agents, 2) and (worlds, agents)
    sim.step_count += 1
    if sim.step_count % choice_stride == 0: # the bots think on the next step, and only then is an observation used
        sim.observation = observe(sim)
    record(sim, observation, reward, cause)
