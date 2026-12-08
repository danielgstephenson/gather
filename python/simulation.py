from __future__ import annotations
import sys
import torch
import torch.nn.functional as F
from torch import Tensor
from math import cos, pi, sin
import os
import json
from pathlib import Path

default_device = 'cuda' if torch.cuda.is_available() else 'cpu'
device = torch.device(os.environ.get('GATHER_DEVICE', default_device))

print("device = " + str(device), file=sys.stderr)
physics_dtype = torch.float32
torch.set_default_device(device)
torch.set_printoptions(sci_mode=False, precision=4)

params = json.loads((Path(__file__).parent.parent / 'shared' / 'params.json').read_text())
time_step: float = params['time_step']
brain_size: int = params['brain_size']
world_radius_min: float = params['world_radius_min']
world_radius_max: float = params['world_radius_max']
agent_radius: float = params['agent_radius']
blade_radius: float = params['blade_radius']
star_radius: float = params['star_radius']
agent_drag: float = params['agent_drag']
blade_drag: float = params['blade_drag']
rock_drag: float = params['rock_drag']
spring_power: float = params['spring_power']
move_power: float = params['move_power']
max_speed: float = params['max_speed']
rock_count: int = params['rock_count']
agent_count: int = params['agent_count']
star_count: int = params['star_count']
charge_time: float = params['charge_time']
star_value: float = params['star_value']
score_decay: float = params['score_decay']

action_vector_list = [[0.0,0.0]]
for i in range(8):
    angle = 2 * pi * i / 8
    vision_dir = [cos(angle), sin(angle)]
    action_vector_list.append(vision_dir)
action_tensor = torch.tensor(action_vector_list,dtype=physics_dtype)
actions = torch.tensor([i for i in range(9)])
action_count = actions.shape[0]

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
        radius = agent_radius * (2 + 4 * torch.rand(sim.count, dtype=physics_dtype))
        super().__init__(sim, radius)
        self.sim.rocks.append(self)
        self.drag = rock_drag
        self.mass = 0.005 * self.radius ** 2

class Star(Orb):
    def __init__(self, sim: Simulation):
        super().__init__(sim, star_radius)
        self.sim.stars.append(self)

class Agent(Orb):
    def __init__(self, sim: Simulation):
        super().__init__(sim, agent_radius)
        self.sim.agents.append(self)
        self.drag = agent_drag
        self.action = torch.zeros(sim.count,1).int()
        self.blade = Blade(self.sim, self)

class Blade(Orb):
    def __init__(self, sim: Simulation, agent: Agent):
        super().__init__(sim, blade_radius)
        self.sim.blades.append(self)
        self.agent = agent
        self.drag = blade_drag

class Simulation:
    def __init__(self, count: int):
        self.count = count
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
    def measure(self):
        self.vector = self.position.unsqueeze(1) - self.position.unsqueeze(2) # (c, n, n, 2), from i to j
        self.distance = magnitude(self.vector) # (c, n, n)
        self.normal = self.vector / self.distance.clamp(min=1e-12).unsqueeze(-1) # (c, n, n, 2)
        self.overlap = self.radius[:, :, None] + self.radius[:, None, :] - self.distance
    def per_world(self, values: list) -> Tensor:
        columns = [torch.as_tensor(v, dtype=physics_dtype, device=device).expand(self.count) for v in values]
        return torch.stack(columns, dim=1) # (c, n)

def set_collision(collides: Tensor, ids_a: Tensor, ids_b: Tensor, value: bool):
    collides[ids_a[:, None], ids_b[None, :]] = value
    collides[ids_b[:, None], ids_a[None, :]] = value

def collide_boundary(sim: Simulation):
    distance = magnitude(sim.position, keepdim=True) # (c, n, 1)
    normal = sim.position / distance.clamp(min=1e-12) # outward
    overlap = distance + sim.radius[:, :, None] - sim.world_radius[:, None, None] # (c, n, 1)
    outward_speed = (sim.velocity * normal).sum(-1, keepdim=True).clamp(min=0)
    hit = overlap > 0
    sim.kick -= torch.where(hit, 2 * outward_speed * normal, 0)
    sim.shift -= torch.where(hit, overlap * normal, 0)

def collide(sim: Simulation):
    collide_boundary(sim)
    relative_velocity = sim.velocity.unsqueeze(2) - sim.velocity.unsqueeze(1)
    impact_speed = (relative_velocity * sim.normal).sum(-1).clamp(min=0)
    scale = torch.where(sim.overlap > 0, sim.pair_scale, 0) # (c, n, n)
    impulse = 2 * (impact_speed * scale).unsqueeze(-1) * sim.normal # on j, from i
    shift = (sim.overlap * scale).unsqueeze(-1) * sim.normal
    sim.kick += sim.inv_mass[:, :, None] * impulse.sum(dim=1)
    sim.shift += sim.inv_mass[:, :, None] * shift.sum(dim=1)

def pull(sim: Simulation):
    vector = sim.vector[:, sim.blade_ids, sim.owner_ids]
    sim.force[:, sim.blade_ids, :] += spring_power * vector

def drift(sim: Simulation):
    velocity = sim.velocity[:, sim.rock_ids, :]
    speed = magnitude(velocity, keepdim=True)
    direction = velocity / speed.clamp(min=1e-12)
    drift_force = torch.where(speed > 0.1 * max_speed, 0, direction * 2 * move_power)
    sim.force[:, sim.rock_ids, :] += drift_force

def charge(sim: Simulation):
    agent_overlap = sim.overlap[:, sim.star_ids[:, None], sim.agent_ids[None, :]] > 0 # (c, stars, agents)
    blade_overlap = sim.overlap[:, sim.star_ids[:, None], sim.blade_ids[None, :]] > 0 # (c, stars, agents)
    overlap = agent_overlap | blade_overlap
    full = sim.charge >= 1
    drained = overlap.any(dim=2) & full # (c, stars)
    collected = overlap.sum(dim=2) == 1 # (c, stars)
    award = overlap & (full & collected).unsqueeze(2) # (c, stars, agents)
    sim.score += star_value * award.sum(dim=1) - score_decay * time_step * sim.score # (c, agents)
    sim.charge = torch.where(drained, 0, sim.charge + time_step / charge_time).clamp(max=1)

def respawn(sim: Simulation):
    hit = sim.overlap[:, sim.blade_ids[:, None], sim.agent_ids[None, :]] > 0 # (c, blades, agents)
    own = sim.owner_ids[:, None] == sim.agent_ids[None, :] # (blades, agents)
    hit = hit & ~own
    dead = hit.any(dim=1) # (c, agents)
    sim.score = torch.where(dead, 0, sim.score)
    spawn = get_random_vectors(sim.count, len(sim.agents), scale = (sim.world_radius - star_radius)[:, None, None]) # (c, agents, 2)
    owner = own.long().argmax(dim=1) # (blades,), which agent each blade belongs to
    agent_mask = dead.unsqueeze(-1) # (c, agents, 1)
    blade_mask = dead[:, owner].unsqueeze(-1) # (c, blades, 1)
    sim.position[:, sim.agent_ids] = torch.where(agent_mask, spawn, sim.position[:, sim.agent_ids])
    sim.velocity[:, sim.agent_ids] = torch.where(agent_mask, 0, sim.velocity[:, sim.agent_ids])
    sim.position[:, sim.blade_ids] = torch.where(blade_mask, spawn[:, owner], sim.position[:, sim.blade_ids])
    sim.velocity[:, sim.blade_ids] = torch.where(blade_mask, 0, sim.velocity[:, sim.blade_ids])

def integrate(sim: Simulation):
    dt = time_step
    inv_mass = sim.inv_mass[:, :, None]
    drag = sim.drag[None, :, None] 
    sim.velocity += sim.kick + sim.force*inv_mass*dt
    sim.velocity *= (1 - drag * dt)
    speed = magnitude(sim.velocity, keepdim=True)
    sim.velocity *= (max_speed / speed.clamp(min=max_speed))
    sim.position += sim.shift + sim.velocity*dt

def step(sim: Simulation):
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

def observe(sim: Simulation)-> Tensor:
    sim.measure()
    constant = torch.ones(sim.count, len(sim.agents), 1, dtype=physics_dtype)
    own_velocity = sim.velocity[:, sim.agent_ids, :] / max_speed # (c, agents, 2)
    own_blade_position = sim.vector[:, sim.agent_ids, sim.blade_ids, :] # (c, agents, 2)
    own_blade_velocity = sim.velocity[:, sim.blade_ids, :] / max_speed # (c, agents, 2)
    k = 3
    star_distance = sim.distance[:, sim.agent_ids[:, None], sim.star_ids[None, :]] # (c, agents, stars)
    nearest_stars = star_distance.topk(k, dim=2, largest=False).indices # (c, agents, k), nearest first
    star_positions = sim.vector[:, sim.agent_ids[:, None], sim.star_ids[None, :]] # (c, agents, stars, 2), relative to the agent
    near_star_positions = torch.take_along_dim(star_positions, nearest_stars[:, :, :, None], dim=2) # (c, agents, k, 2)
    near_star_charges = torch.take_along_dim(sim.charge[:, None, :], nearest_stars, dim=2) # (c, agents, k)
    own_position = sim.position[:, sim.agent_ids, :] # (c, agents, 2)
    dist_to_center = magnitude(own_position, keepdim=True) # (c, agents, 1)
    world_radius = sim.world_radius[:, None, None] # (c, 1, 1)
    to_boundary = own_position / dist_to_center.clamp(min=1e-12) * (world_radius - dist_to_center) # (c, agents, 2)
    score = sim.score[:, :, None] # (c, agents, 1)
    parts = [
        constant,
        score / 200,
        saturate(to_boundary, 300),
        own_velocity,
        saturate(own_blade_position, 100),
        own_blade_velocity,
        saturate(near_star_positions, 300),
        near_star_charges
    ]
    return torch.cat([part.flatten(start_dim=2) for part in parts], dim=2)

def get_random_directions(*size: int)->Tensor:
    normals = torch.randn(*size, 2, dtype=physics_dtype)
    unit = F.normalize(normals, dim=-1)
    return unit

def get_random_vectors(*size: int, scale: float | Tensor) ->Tensor:
    directions = get_random_directions(*size)
    scales = scale*torch.sqrt(torch.rand(*size, dtype=physics_dtype)).unsqueeze(-1)
    return scales*directions

def magnitude(x: Tensor, keepdim: bool = False) -> Tensor:
    return x.norm(dim=-1, keepdim=keepdim)

def clamp_length(x: Tensor, bound: float) -> Tensor:
    return x * (bound / magnitude(x, keepdim=True).clamp(min=bound))

def saturate(x: Tensor, bound: float) -> Tensor:
    return clamp_length(x, bound) / bound
