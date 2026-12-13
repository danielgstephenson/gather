from __future__ import annotations
from typing import TYPE_CHECKING, NamedTuple
import torch
from torch import Tensor
from config import agent_count, memory_size, memory_stride
if TYPE_CHECKING:
    from simulation import Simulation

class Memory(NamedTuple): # what each agent remembers, one row per stored observation
    vector: Tensor # (worlds, agents, memory_size, embed_size), the snapshot from encode
    position: Tensor # (worlds, agents, memory_size, 2), where the observer was, absolute; the model only ever uses differences
    time: Tensor # (worlds, agents, memory_size, 1), when the observation was taken
    hidden: Tensor # (worlds, agents, memory_size), true for a slot that holds nothing

def get_empty_memory(sim: Simulation) -> Memory:
    snapshot = sim.model.encode(sim.observation) # (worlds * agents, embed_size), only to learn the embed_size
    shape = (sim.world_count, agent_count, memory_size)
    return Memory(
        vector=torch.zeros(*shape, snapshot.shape[-1]),
        position=torch.zeros(*shape, 2),
        time=torch.zeros(*shape, 1),
        hidden=torch.ones(shape, dtype=torch.bool) # nothing is remembered yet
    )

def remember(sim: Simulation):
    if sim.step_count % memory_stride != 0:
        return
    slot = (sim.step_count // memory_stride) % memory_size # once every slot is used, the oldest is overwritten
    with torch.no_grad():
        snapshot = sim.model.encode(sim.observation) # (worlds * agents, embed_size)
    sim.memory.vector[:, :, slot] = snapshot.reshape(sim.world_count, agent_count, -1) # (worlds, agents, embed_size)
    sim.memory.position[:, :, slot] = sim.observation.position
    sim.memory.time[:, :, slot] = sim.observation.time
    sim.memory.hidden[:, :, slot] = False