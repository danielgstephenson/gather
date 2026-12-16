from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from torch import Tensor
from config import move_power, action_tensor, action_count, time_step, choice_stride
if TYPE_CHECKING:
    from simulation import Simulation

def choose(sim: Simulation, choice: Tensor) -> Tensor: # choice is (worlds, agents), what the bot would do now
    shape = sim.action.shape
    random = torch.rand(shape) < sim.action_noise # a share of the choices are made at random
    choice = torch.where(random, torch.randint(0, action_count, shape), choice)
    chance = choice_stride * time_step / sim.hold_time # of an opportunity, on a step where the bot may get one
    opportunity = torch.rand(shape) < chance # otherwise the action in force continues
    sim.action = torch.where(opportunity, choice, sim.action)
    return opportunity # (worlds, agents), whether the bot could choose at this step

def push(sim: Simulation): # every agent thrusts by its action in force
    action = torch.where(sim.pilot >= 0, sim.pilot, sim.action) # (worlds, agents), a piloted agent ignores the bot
    sim.force[:, sim.agent_ids] = action_tensor[action] * move_power