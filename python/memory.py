from __future__ import annotations
from typing import TYPE_CHECKING, NamedTuple
import torch
from torch import Tensor
from config import agent_count, memory_size, summary_width, time_step
if TYPE_CHECKING:
    from simulation import Simulation

position_waves = [5.0 * 3 ** k for k in range(7)] # wavelengths for each axis, from 5 to 3645 units

def get_frequencies() -> Tensor: # (turning_pairs, 3), radians per slot of time, per unit of x, per unit of y
    harmonics = range(1, summary_width // 2 + 1) # the waves that fit a whole number of times into a full bag
    time = [[2 * torch.pi * k / summary_width, 0.0, 0.0] for k in harmonics]
    x = [[0.0, 2 * torch.pi / wave, 0.0] for wave in position_waves]
    y = [[0.0, 0.0, 2 * torch.pi / wave] for wave in position_waves]
    return torch.tensor(time + x + y)

frequency = get_frequencies() # fixed, not learned
turning_pairs = frequency.shape[0] # pairs of a query or key that are rotated

def get_turn(position: Tensor, time: Tensor, stride: int) -> Tensor: # (..., turning_pairs), complex
    steps = torch.cat([time / (stride * time_step), position], dim=-1) # (..., 3), time in slots, then x and y
    angle = steps @ frequency.T # the angle of each pair, from a time and place alone
    return torch.polar(torch.ones_like(angle), angle) # multiplying a pair by this rotates it by the angle

class Bag(NamedTuple): # a bag of tagged summaries
    summary: Tensor # (batch, summary_width, embed_size), the embedded memory
    position: Tensor # (batch, summary_width, 2), where the observer was, absolute; the model uses only differences
    time: Tensor # (batch, summary_width, 1), when the observation was taken
    hidden: Tensor # (batch, summary_width), true for a slot that holds nothing
    turn: Tensor # (batch, summary_width, turning_pairs), complex, rotations for the memory's time and place
    
class Ring: # the newest memories of every agent, one written every stride steps
    def __init__(self, sim: Simulation, stride: int):
        summary = sim.model.encode1(sim.observation) # (worlds * agents, embed_size), only to learn the embed_size
        shape = (sim.world_count, agent_count, memory_size)
        self.stride = stride # simulation steps between memories
        self.summary = torch.zeros(*shape, summary.shape[-1])
        self.position = torch.zeros(*shape, 2)
        self.time = torch.zeros(*shape, 1)
        self.hidden = torch.ones(shape, dtype=torch.bool) # nothing is remembered yet
        self.turn = torch.zeros(*shape, turning_pairs, dtype=torch.complex64)
    def is_due(self, step_count: int) -> bool: # whether a memory is written at this step
        return step_count % self.stride == 0
    def write(self, step_count: int, summary: Tensor, position: Tensor, time: Tensor): # one memory for every agent
        slot = (step_count // self.stride) % memory_size # once every slot is used, the oldest is overwritten
        self.summary[:, :, slot] = summary # (worlds, agents, embed_size)
        self.position[:, :, slot] = position
        self.time[:, :, slot] = time
        self.hidden[:, :, slot] = False
        self.turn[:, :, slot] = get_turn(position, time, self.stride) # fixed once written
    def clear(self, chosen: Tensor): # chosen is (worlds,), the worlds that forget everything
        self.hidden[chosen] = True
    def read(self, world: Tensor, agent: Tensor, step_count: Tensor) -> Bag: # the bag each agent had at a step
        newest = ((step_count - 1) // self.stride) % memory_size # (batch,), the last slot written before the step
        slots = (newest[:, None] - torch.arange(summary_width)) % memory_size # (batch, summary_width)
        fields = (self.summary, self.position, self.time, self.hidden, self.turn)
        return Bag(*(field[world[:, None], agent[:, None], slots] for field in fields)) # (batch, summary_width, ..)
    def read_all(self, step_count: int) -> Bag: # every agent's bag at a step, (worlds * agents, summary_width, ...)
        world_count = self.hidden.shape[0]
        world = torch.arange(world_count).repeat_interleave(agent_count) # (worlds * agents,)
        agent = torch.arange(agent_count).repeat(world_count) # (worlds * agents,)
        return self.read(world, agent, torch.full_like(world, step_count))

def get_bags(sim: Simulation) -> tuple[Bag, Bag]: # what every agent may look back on at the current step
    return sim.memory1.read_all(sim.step_count), sim.memory2.read_all(sim.step_count)

def remember(sim: Simulation, token1: Tensor, token2: Tensor): # each ring keeps the tokens of one level
    position, time = sim.observation.position, sim.observation.time
    for ring, token in ((sim.memory1, token1), (sim.memory2, token2)):
        if ring.is_due(sim.step_count):
            token = token.reshape(sim.world_count, agent_count, -1) # (worlds, agents, embed_size)
            ring.write(sim.step_count, token, position, time)