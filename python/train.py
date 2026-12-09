import os
import torch
from torch import Tensor
from typing import Any
from config import brain_size, time_step
from model import BotModel, checkpoint_path, load_checkpoint
from simulation import Simulation, step
from bot import rerandomize

sim = Simulation(count=1000,block_size=300)
model = sim.model
observation_size = model.observation_size
opt = torch.optim.AdamW(model.parameters(),lr=1e-4)

epoch = 0
bootstrap_step = 150
horizon = 30
p = max(0, min(1, time_step/horizon))

def get_targets() -> Tensor:
    count = sim.block_size - bootstrap_step # entries that can be trained
    with torch.no_grad():
        target = model.value(sim.states[:, :, bootstrap_step:, :]) # (c, agents, count)
    for j in reversed(range(bootstrap_step)):
        target = p * sim.rewards[:, :, j:j + count] + (1 - p) * target
    return target

def save_checkpoint():
    checkpoint: dict[str, Any] = {
        'model': model.state_dict(),
        'opt': opt.state_dict(),
        'epoch': epoch,
        'observation_size': observation_size,
        'brain_size': brain_size
    }
    temp_path = checkpoint_path + '.tmp'
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, checkpoint_path)

checkpoint = load_checkpoint(model, sim.device)
if checkpoint is None:
    save_checkpoint()
else:
    print(f'Loaded checkpoint from {checkpoint_path}')
    opt.load_state_dict(checkpoint['opt'])
    epoch = checkpoint['epoch']

def get_loss(model: BotModel, state: Tensor, action: Tensor, policy: Tensor, target: Tensor) -> Tensor:
    value = model.value(state)
    gap = model.gap(state)
    q = value.detach()[..., None] + (action - policy) * gap
    value_loss = (target - value).square().mean()
    gap_loss = (target[..., None] - q).square().sum(dim=-1).mean()
    return value_loss + gap_loss

print('Training...')
try:
    while True:
        step(sim)
        if sim.cursor == 0:
            # under construction...
            epoch += 1
except KeyboardInterrupt:
    print('\nKeyboardInterrupt detected. Saving checkpoint...')
    save_checkpoint()
    print('Checkpoint saved.')
    raise