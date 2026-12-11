from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import Tensor
from config import move_power, action_tensor
if TYPE_CHECKING:
    from simulation import Simulation
    from observe import Observation

def act(sim: Simulation, action: Tensor):
    action = torch.where(sim.pilot >= 0, sim.pilot, action) # (worlds, agents), a piloted agent ignores the bot
    sim.force[:, sim.agent_ids] = action_tensor[action] * move_power

def record(sim: Simulation, observation: Observation, reward: Tensor):
    for buffer, value in zip(sim.observations, observation):
        buffer[:, :, sim.cursor] = value
    sim.rewards[:, :, sim.cursor] = reward # (worlds, agents), the change in score over the step
    sim.cursor = (sim.cursor + 1) % sim.block_size