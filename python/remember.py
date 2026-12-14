from __future__ import annotations
from typing import TYPE_CHECKING, NamedTuple, TypeVar
import torch
from torch import Tensor
from config import agent_count, memory_size, memory_stride, summary_width
if TYPE_CHECKING:
    from simulation import Simulation

class Memory(NamedTuple): 
    summary: Tensor # (worlds, agents, memory_size, embed_size), the embedded memory
    position: Tensor # (worlds, agents, memory_size, 2), where the observer was, absolute; the model only ever uses differences
    time: Tensor # (worlds, agents, memory_size, 1), when the observation was taken
    hidden: Tensor # (worlds, agents, memory_size), true for a slot that holds nothing

def get_empty_memory(sim: Simulation) -> Memory:
    summary = sim.model.encode1(sim.observation) # (worlds * agents, embed_size), only to learn the embed_size
    shape = (sim.world_count, agent_count, memory_size)
    return Memory(
        summary=torch.zeros(*shape, summary.shape[-1]),
        position=torch.zeros(*shape, 2),
        time=torch.zeros(*shape, 1),
        hidden=torch.ones(shape, dtype=torch.bool) # nothing is remembered yet
    )

Step = TypeVar('Step', int, Tensor)

def get_slot(step_count: Step) -> Step: # the slot of the newest memory written before a step
    return ((step_count - 1) // memory_stride) % memory_size

def write(memory: Memory, slot: int, summary: Tensor, position: Tensor, time: Tensor): # fill one slot for every agent
    memory.summary[:, :, slot] = summary # (worlds, agents, embed_size)
    memory.position[:, :, slot] = position
    memory.time[:, :, slot] = time
    memory.hidden[:, :, slot] = False

def get_bag(memory: Memory, world: Tensor, agent: Tensor, slot: Tensor) -> Memory: # the newest memories as of a slot
    slots = (slot[:, None] - torch.arange(summary_width)) % memory_size # (batch, summary_width), newest first
    return Memory(*(field[world[:, None], agent[:, None], slots] for field in memory)) # (batch, summary_width, ...)

def get_recent1(sim: Simulation, slot: int) -> Memory: # every agent's bag of recent level 1 memories
    world = torch.arange(sim.world_count).repeat_interleave(agent_count) # (worlds * agents,)
    agent = torch.arange(agent_count).repeat(sim.world_count) # (worlds * agents,)
    return get_bag(sim.memory1, world, agent, torch.full_like(world, slot)) # (worlds * agents, summary_width, ...)

def summarize2(sim: Simulation, slot: int) -> Tensor: # every agent's summary of recent level 1 memories
    with torch.no_grad():
        summary2 = sim.model.recall2(sim.observation, get_recent1(sim, slot)) # (worlds * agents, embed_size)
    return summary2.reshape(sim.world_count, agent_count, -1)

def remember(sim: Simulation, summary1: Tensor):
    if sim.step_count % memory_stride != 0:
        return
    slot = (sim.step_count // memory_stride) % memory_size # once every slot is used, the oldest is overwritten
    position, time = sim.observation.position, sim.observation.time
    write(sim.memory1, slot, summary1.reshape(sim.world_count, agent_count, -1), position, time)
    write(sim.memory2, slot, summarize2(sim, slot), position, time) # level 1 summarized, the new memory included