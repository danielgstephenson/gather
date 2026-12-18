# The memory that goes with bot.py and recall.py. It is built beside memory.py and will replace it.
# A memory is a summary tagged with where and when it was made. A ring keeps memories and a bag is a window of them.
# A summary is a bundle everywhere: a ring and a bag hold its scalars and its vectors side by side.

from typing import NamedTuple
import torch
from torch import Tensor
from equivariance import Bundle
from config import *

class Bag(NamedTuple): # a window of memories: summaries tagged with where and when they were made
    scalars: Tensor # (batch, window_width, scalar_count), the scalars of each summary
    vectors: Tensor # (batch, window_width, vector_count), complex, the vectors of each summary
    position: Tensor # (batch, window_width, 2), where the observer was, absolute; the model uses only differences
    time: Tensor # (batch, window_width, 1), when the observation was taken
    hidden: Tensor # (batch, window_width), true for a slot that holds nothing

class Ring: # the newest memories of every agent, one written every stride steps
    def __init__(self, world_count: int, scalar_count: int, vector_count: int, stride: int):
        shape = (world_count, agent_count, memory_size)
        self.stride = stride # simulation steps between memories
        self.scalars = torch.zeros(*shape, scalar_count)
        self.vectors = torch.zeros(*shape, vector_count, dtype=torch.cfloat)
        self.position = torch.zeros(*shape, 2)
        self.time = torch.zeros(*shape, 1)
        self.hidden = torch.ones(shape, dtype=torch.bool) # nothing is remembered yet
    def is_due(self, step_count: int) -> bool: # whether a memory is written at this step
        return step_count % self.stride == 0
    # Inputs:
    #   summary: a bundle of (worlds * agents, scalar_count) and (worlds * agents, vector_count), one for every agent
    #   position: (worlds, agents, 2) and time: (worlds, agents, 1), where and when the summary was made
    def write(self, step_count: int, summary: Bundle, position: Tensor, time: Tensor):
        slot = (step_count // self.stride) % memory_size # once every slot is used, the oldest is overwritten
        lead = self.hidden.shape[:2] # (worlds, agents)
        self.scalars[:, :, slot] = summary.scalars.reshape(*lead, -1)
        self.vectors[:, :, slot] = summary.vectors.reshape(*lead, -1)
        self.position[:, :, slot] = position
        self.time[:, :, slot] = time
        self.hidden[:, :, slot] = False
    def clear(self, chosen: Tensor): # chosen is (worlds,), the worlds that forget everything
        self.hidden[chosen] = True
    def read(self, world: Tensor, agent: Tensor, step_count: Tensor) -> Bag: # the bag each agent had at a step
        newest = ((step_count - 1) // self.stride) % memory_size # (batch,), the last slot written before the step
        slots = (newest[:, None] - torch.arange(window_width)) % memory_size # (batch, window_width), newest first
        fields = (self.scalars, self.vectors, self.position, self.time, self.hidden)
        return Bag(*(field[world[:, None], agent[:, None], slots] for field in fields)) # (batch, window_width, ...)
    def read_all(self, step_count: int) -> Bag: # every agent's bag at a step, (worlds * agents, window_width, ...)
        world_count = self.hidden.shape[0]
        world = torch.arange(world_count).repeat_interleave(agent_count) # (worlds * agents,)
        agent = torch.arange(agent_count).repeat(world_count) # (worlds * agents,)
        return self.read(world, agent, torch.full_like(world, step_count))
