import os
import torch
import shutil
import copy
from pathlib import Path
from torch import Tensor
from typing import Any
from model import BotModel, checkpoint_path, checkpoint_stem, load_checkpoint
from observe import Archive
from rotate import rotate_archive
from simulation import Simulation, step
from reset import reset

log_path = Path(__file__).parent / 'train.log'
log_file = open(log_path, 'a', buffering=1) # append, so the record survives restarts
def log(message: str):
    log_file.write(message + '\n')

world_count = 4000 # the number of worlds per simulation
block_size = 3000 # the number of steps per block
block_count = 1 # the number of blocks before a world is reset
refresh_epochs = 5 # the number of epochs before the target model is refreshed
stride = 5 # the number of steps between window starts
horizon = 800 # the number of steps per window
batch_size = 2000 # the number of samples per batch

epoch = 0

sim = Simulation(world_count,block_size)
target_model = sim.model # acts in the simulation and values the tail, refreshed every few epochs
model = copy.deepcopy(target_model) # the model being trained
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

p = max(0, min(1, 1/800))

def get_targets() -> Tensor:
    window_count = sim.block_size - horizon # total windows that fit in the block
    target = sim.values[:, :, horizon::stride].clone() # (worlds, agents, windows), bootstrap on the value at the end of each window
    for j in reversed(range(horizon)):
        target = p * sim.rewards[:, :, j:j + window_count:stride] + (1 - p) * target
    return target # (worlds, agents, windows), the discounted gain in score, for every stride-th window

def save_checkpoint():
    checkpoint: dict[str, Any] = {
        'model': model.state_dict(),
        'target_model': target_model.state_dict(),
        'opt': opt.state_dict(),
        'epoch': epoch
    }
    temp_path = checkpoint_path + '.tmp'
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, checkpoint_path)
    shutil.copy(checkpoint_path, f'{checkpoint_stem}.{epoch}.pt') # keep every epoch

checkpoint = load_checkpoint(model, sim.device)
if checkpoint is not None:
    print(f'Loaded checkpoint from {checkpoint_path}')
    opt.load_state_dict(checkpoint['opt'])
    epoch = checkpoint['epoch']
    target_model.load_state_dict(checkpoint.get('target_model', checkpoint['model']))
    for group in opt.param_groups:
        group['lr'] = 3e-4 # the saved state would otherwise restore the old rate
if checkpoint is None:
    save_checkpoint()

def get_loss(model: BotModel, archive: Archive, target: Tensor) -> Tensor:
    return (target - model.value(archive)).square().mean()

def get_samples(buffer: Tensor, window_count: int) -> Tensor:
    trained = buffer[:, :, :window_count:stride] # (worlds, agents, windows, ...), every stride-th window
    return trained.flatten(end_dim=2) # (samples, ...), worlds, agents and windows merged

def train_on_block() -> float:
    window_count = sim.block_size - horizon # total windows that fit in the block
    samples = Archive(
        observer=get_samples(sim.archive.observer, window_count),
        boundary=get_samples(sim.archive.boundary, window_count),
        stars=get_samples(sim.archive.stars, window_count),
        position=get_samples(sim.archive.position, window_count),
        time=get_samples(sim.archive.time, window_count),
    )
    block_angle = sim.angle[:, None, None].expand(sim.archive.time.shape[:3]) # (worlds, agents, block_size)
    samples = rotate_archive(samples, get_samples(block_angle, window_count))
    targets = get_targets().flatten() # (samples,), already strided
    total_loss = 0.0
    batches = torch.randperm(targets.shape[0]).split(batch_size)
    for batch in batches:
        batch_archive = Archive(
            observer=samples.observer[batch],
            boundary=samples.boundary[batch],
            stars=samples.stars[batch],
            position=samples.position[batch],
            time=samples.time[batch],
        )
        loss = get_loss(model, batch_archive, targets[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
    loss = total_loss / len(batches)
    r2 = 1 - loss / targets.var().item() # share of the targets' variance that the value explains
    return r2

reset(sim, torch.ones(sim.world_count, dtype=torch.bool))
log(f'start at epoch {epoch} | worlds: {world_count}, noise: {sim.noise},  hold: {sim.hold}, refresh_epochs: {refresh_epochs}')

print('Training...')
world_age = torch.randint(0, block_count, (sim.world_count,)) # (worlds,)
try:
    while True:
        step(sim)
        if sim.cursor == 0:
            r2 = train_on_block()
            world_age += 1
            done = world_age >= block_count # (worlds,)
            full_share = (sim.charge >= 1).float().mean().item()
            reset(sim, done)
            world_age[done] = 0
            epoch += 1
            if epoch % refresh_epochs == 0:
                target_model.load_state_dict(model.state_dict())
            save_checkpoint()
            net = sim.rewards.mean().item() # points per second
            log(f"epoch: {epoch} | full_share: {full_share:.4f}, net: {net:.4f}, r2: {r2:.3f}")
except KeyboardInterrupt:
    print('\nKeyboardInterrupt detected. Saving checkpoint...')
    save_checkpoint()
    print('Checkpoint saved.')
    raise