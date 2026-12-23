# A memory is a summary tagged with where and when it was made. A ring keeps memories and a bag is a window of them.
# A summary is a bundle everywhere: in the model, in a ring and in a bag.

from __future__ import annotations
from typing import TYPE_CHECKING, NamedTuple
import torch
from torch import Tensor
from equivariance import Bundle
from config import *
if TYPE_CHECKING:
    from simulation import Simulation

class Bag(NamedTuple): # a window of memories: summaries tagged with where and when they were made
    summaries: Bundle # (batch, window_width, scalar_count) and (batch, window_width, vector_count)
    position: Tensor # (batch, window_width, 2), where the observer was, absolute; the model uses only differences
    time: Tensor # (batch, window_width, 1), when the observation was taken
    hidden: Tensor # (batch, window_width), true for a slot that holds nothing

class Ring: # the newest memories of every agent, one written every stride steps
    def __init__(self, world_count: int, scalar_count: int, vector_count: int, stride: int):
        shape = (world_count, agent_count, memory_size)
        self.stride = stride # simulation steps between memories
        vectors = torch.zeros(*shape, vector_count, dtype=torch.cfloat)
        self.summaries = Bundle(torch.zeros(*shape, scalar_count), vectors) # (worlds, agents, memory_size, ...)
        self.position = torch.zeros(*shape, 2)
        self.time = torch.zeros(*shape, 1, dtype=torch.long)
        self.hidden = torch.ones(shape, dtype=torch.bool) # nothing is remembered yet
    def is_due(self, step_count: int) -> bool: # whether a memory is written at this step
        return step_count % self.stride == 0
    # Inputs, where others is the number of agents of one kind:
    #   summary: a bundle of (worlds * others, scalar_count) and (worlds * others, vector_count), one for each of them
    #   position: (worlds, others, 2) and time: (worlds, others, 1), where and when the summary was made
    #   kind: (agents,), true for the agents the summaries belong to
    def write(self, step_count: int, summary: Bundle, position: Tensor, time: Tensor, kind: Tensor):
        slot = (step_count // self.stride) % memory_size # once every slot is used, the oldest is overwritten
        lead = position.shape[:2] # (worlds, others)
        self.summaries.scalars[:, kind, slot] = summary.scalars.reshape(*lead, -1) # into the ring's own tensors
        self.summaries.vectors[:, kind, slot] = summary.vectors.reshape(*lead, -1)
        self.position[:, kind, slot] = position
        self.time[:, kind, slot] = time
        self.hidden[:, kind, slot] = False
    def clear(self, chosen: Tensor): # chosen is (worlds,), the worlds that forget everything
        self.hidden[chosen] = True
    def read(self, world: Tensor, agent: Tensor, step_count: Tensor) -> Bag: # the bag each agent had at a step
        newest = ((step_count - 1) // self.stride) % memory_size # (batch,), the last slot written before the step
        slots = (newest[:, None] - torch.arange(window_width)) % memory_size # (batch, window_width), newest first
        pick = (world[:, None], agent[:, None], slots) # the same memories from every tensor of the ring
        summaries = Bundle(self.summaries.scalars[pick], self.summaries.vectors[pick])
        return Bag(summaries, self.position[pick], self.time[pick], self.hidden[pick]) # (batch, window_width, ...)
    # read_all gives the bag of every agent of one kind at a step, (worlds * others, window_width, ...)
    def read_all(self, step_count: int, kind: Tensor) -> Bag: # kind is (agents,), true for the agents to read
        world_count = self.hidden.shape[0]
        others = kind.nonzero().squeeze(-1) # (others,), which agents they are
        world = torch.arange(world_count).repeat_interleave(len(others)) # (worlds * others,)
        agent = others.repeat(world_count) # (worlds * others,)
        return self.read(world, agent, torch.full_like(world, step_count))

# get_bags gives what every agent of one kind may look back on at the current step
def get_bags(sim: Simulation, kind: Tensor) -> tuple[Bag, Bag]:
    return sim.memories1.read_all(sim.step_count, kind), sim.memories2.read_all(sim.step_count, kind)

# remember keeps the tokens of one kind of agent, each ring keeping the tokens of one level.
# step_count is the step the tokens were thought at, which is the step of the current observation.
def remember(sim: Simulation, token1: Bundle, token2: Bundle, kind: Tensor, step_count: int):
    position, time = sim.observation.position[:, kind], sim.observation.time[:, kind]
    for ring, token in ((sim.memories1, token1), (sim.memories2, token2)):
        if ring.is_due(step_count):
            ring.write(step_count, token, position, time, kind)
