from __future__ import annotations
import sys
import torch
import torch.nn.functional as F
from torch import Tensor, tensor
from math import cos, pi, sin

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("device = " + str(device), file=sys.stderr)
physics_dtype = torch.float32
torch.set_default_device(device)
torch.set_printoptions(sci_mode=False, precision=4)

time_step = 0.02
world_radius = 200
agent_radius = 15
blade_radius = 10
star_radius = 20
agent_drag = 2.0
blade_drag = 0.4
spring_power = 4
move_power = 150
max_speed = 200

action_vector_list = [[0.0,0.0]]
for i in range(8):
    angle = 2 * pi * i / 8
    vision_dir = [cos(angle), sin(angle)]
    action_vector_list.append(vision_dir)
action_tensor = torch.tensor(action_vector_list,dtype=physics_dtype)
actions = torch.tensor([i for i in range(9)])
action_count = actions.shape[0]

class Entity:
    def __init__(self, world: World):
        self.world = world
        self.index = len(world.entities)
        world.entities.append(self)

class Orb(Entity):
    def __init__(self, world: World, radius: int):
        super().__init__(world)
        self.orb_index = len(world.orbs)
        self.world.orbs.append(self)
        self.radius = radius
        self.mass = 0.004 * self.radius ** 2
        self.inv_mass = 1 / self.mass
        self.drag = 0
    @property
    def position(self) -> Tensor: 
        return self.world.position[:, self.orb_index]
    @position.setter
    def position(self, value: Tensor):
        self.world.position[:, self.orb_index] = value
    @property
    def velocity(self) -> Tensor:
        return self.world.velocity[:, self.orb_index]
    @velocity.setter
    def velocity(self, value: Tensor):
        self.world.velocity[:, self.orb_index] = value
    @property
    def force(self) -> Tensor:
        return self.world.force[:, self.orb_index]
    @force.setter
    def force(self, value: Tensor):
        self.world.force[:, self.orb_index] = value
    @property
    def impulse(self) -> Tensor:
        return self.world.impulse[:, self.orb_index]
    @impulse.setter
    def impulse(self, value: Tensor):
        self.world.impulse[:, self.orb_index] = value
    @property
    def shift(self) -> Tensor:
        return self.world.shift[:, self.orb_index]
    @shift.setter
    def shift(self, value: Tensor):
        self.world.shift[:, self.orb_index] = value


class Rock(Orb):
    def __init__(self, world: World, radius: int):
        super().__init__(world, radius)
        self.world.rocks.append(self)

class Star(Orb):
    def __init__(self, world: World):
        super().__init__(world, star_radius)
        self.world.stars.append(self)

class Agent(Orb):
    def __init__(self, world: World):
        super().__init__(world, agent_radius)
        self.world.agents.append(self)
        self.drag = agent_drag
        self.action = torch.zeros(world.count,1).int()
        self.blade = Blade(self.world, self)

class Blade(Orb):
    def __init__(self, world: World, agent: Agent):
        super().__init__(world, blade_radius)
        self.world.blades.append(self)
        self.agent = agent
        self.drag = blade_drag

class World:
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

    def build(self):
        n = len(self.orbs)
        shape = (self.count, n, 2)
        self.position = torch.zeros(shape, dtype=physics_dtype)
        self.velocity = torch.zeros(shape, dtype=physics_dtype)
        self.force = torch.zeros(shape, dtype=physics_dtype)
        self.impulse = torch.zeros(shape, dtype=physics_dtype)
        self.shift = torch.zeros(shape, dtype=physics_dtype)
        self.radius = torch.tensor([o.radius for o in self.orbs], dtype=physics_dtype)
        self.inv_mass = torch.tensor([o.inv_mass for o in self.orbs], dtype=physics_dtype)
        self.drag = torch.tensor([o.drag for o in self.orbs], dtype=physics_dtype)
        self.rock_ids = torch.tensor([w.orb_index for w in self.rocks],dtype=torch.long)
        self.agent_ids = torch.tensor([a.orb_index for a in self.agents],dtype=torch.long)
        self.blade_ids = torch.tensor([b.orb_index for b in self.blades], dtype=torch.long)
        self.star_ids = torch.tensor([b.orb_index for b in self.stars], dtype=torch.long)
        mass_factor = self.inv_mass[:, None] + self.inv_mass[None, :] # (n, n)
        collides = ~torch.eye(n, dtype=torch.bool)
        set_collision(collides, self.agent_ids, self.blade_ids, False)
        set_collision(collides, self.star_ids, torch.arange(n), False)
        set_collision(collides, self.star_ids, self.star_ids, True)
        set_collision(collides, self.star_ids, self.rock_ids, True)
        collides.fill_diagonal_(False)
        self.pair_scale = torch.where(collides, 1 / mass_factor, 0)
        self.measure()

    def measure(self):
        self.vector = self.position.unsqueeze(1) - self.position.unsqueeze(2) # (c, n, n, 2), from i to j
        self.distance = self.vector.norm(dim=-1) # (c, n, n)
        self.normal = self.vector / self.distance.clamp(min=1e-12).unsqueeze(-1) # (c, n, n, 2)
        self.overlap = self.radius[:, None] + self.radius[None, :] - self.distance

def collide(world: World):
    relative_velocity = world.velocity.unsqueeze(2) - world.velocity.unsqueeze(1)
    impact_speed = (relative_velocity * world.normal).sum(-1).clamp(min=0)
    scale = torch.where(world.overlap > 0, world.pair_scale, 0) # (c, n, n)
    impulse = (impact_speed * scale).unsqueeze(-1) * world.normal # on j, from i
    shift = (world.overlap * scale).unsqueeze(-1) * world.normal
    world.impulse += impulse.sum(dim=1)
    world.shift += world.inv_mass[None, :, None] * shift.sum(dim=1)

def set_collision(collides: Tensor, ids_a: Tensor, ids_b: Tensor, value: bool):
    collides[ids_a[:, None], ids_b[None, :]] = value
    collides[ids_b[:, None], ids_a[None, :]] = value