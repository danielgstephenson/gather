from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import Tensor
from config import move_power, action_tensor, action_count
if TYPE_CHECKING:
    from simulation import Simulation
    from observe import Archive

def act(sim: Simulation, action: Tensor):
    if sim.step_count % sim.hold == 0:
        sim.wander = torch.rand(sim.wander.shape) < sim.noise
        sim.random_action = torch.randint(0, action_count, sim.wander.shape)
    action = torch.where(sim.wander, sim.random_action, action) # (worlds, agents), a wandering agent ignores the bot
    action = torch.where(sim.pilot >= 0, sim.pilot, action) # (worlds, agents), a piloted agent ignores both
    sim.force[:, sim.agent_ids] = action_tensor[action] * move_power