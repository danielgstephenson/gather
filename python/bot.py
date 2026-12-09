from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import Tensor
from config import move_power, action_tensor
if TYPE_CHECKING:
    from simulation import Simulation

action_table = torch.tensor([0, 1, 3, 2, 5, 0, 4, 3, 7, 8, 0, 1, 6, 7, 5, 0]) # action for each 4-bit code
bit_place = torch.tensor([1, 2, 4, 8])
def bot_actions(sim: Simulation) -> Tensor:
    code = (sim.brain[..., :4].long() * bit_place).sum(dim=-1) # (c, agents), 0 to 15
    return action_table[code] # (c, agents), 0 to 8

def think(sim: Simulation) -> tuple[Tensor, Tensor, Tensor]:
    state = torch.cat([sim.observation, sim.brain], dim=-1) # what the neurons see
    brain, policy = sim.model.think(state)
    sim.brain = brain
    return state, brain, policy

def act(sim: Simulation):
    actions = torch.where(sim.pilot >= 0, sim.pilot, bot_actions(sim)) # (c, agents)
    sim.force[:, sim.agent_ids] = action_tensor[actions] * move_power

def record(sim: Simulation, state: Tensor, brain: Tensor, policy: Tensor):
    sim.states[:, :, sim.cursor, :] = state
    sim.brains[:, :, sim.cursor, :] = brain
    sim.policies[:, :, sim.cursor, :] = policy
    sim.rewards[:, :, sim.cursor] = sim.score
    sim.cursor = (sim.cursor + 1) % sim.block_size

def rerandomize(sim: Simulation, fraction: float):
    chosen = torch.rand(sim.count, len(sim.agents), 1) < fraction # (c, agents, 1)
    fresh = torch.randint(0, 2, sim.brain.shape, dtype=sim.brain.dtype) # (c, agents, brain_size)
    sim.brain = torch.where(chosen, fresh, sim.brain)