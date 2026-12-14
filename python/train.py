import os
import time
import torch
import shutil
import copy
from pathlib import Path
from torch import Tensor
from typing import Any
from config import world_count, block_size, stride, batch_size, block_count, epoch_size, time_step, \
    horizon_start, horizon_max, horizon_growth, burn_in, epoch_count
from model import Bot, checkpoint_path, checkpoint_stem, load_checkpoint
from observe import Archive
from simulation import Simulation, step
from reset import reset
from remember import Memory, get_bag, get_recent1, get_slot

log_path = Path(__file__).parent / 'train.log'
log_file = open(log_path, 'a', buffering=1) # append, so the record survives restarts
def log(message: str):
    log_file.write(message + '\n')

epoch = 0
horizon = horizon_start # the expected horizon (in seconds)

sim = Simulation(world_count,block_size)
target_model = sim.model # acts in the simulation and values the tail, refreshed every epoch
model = copy.deepcopy(target_model) # the model being trained
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

def save_checkpoint():
    checkpoint: dict[str, Any] = {
        'model': model.state_dict(),
        'target_model': target_model.state_dict(),
        'opt': opt.state_dict(),
        'epoch': epoch,
        'horizon': horizon,
    }
    temp_path = checkpoint_path + '.tmp'
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, checkpoint_path)
    if epoch % 10 == 0:
        shutil.copy(checkpoint_path, f'{checkpoint_stem}.{epoch}.pt') # keep every tenth epoch

checkpoint = load_checkpoint(model, sim.device)
if checkpoint is not None:
    print(f'Loaded checkpoint from {checkpoint_path}')
    opt.load_state_dict(checkpoint['opt'])
    epoch = checkpoint['epoch']
    horizon = checkpoint['horizon']
    target_model.load_state_dict(checkpoint.get('target_model', checkpoint['model']))
if checkpoint is None:
    save_checkpoint()

def get_targets() -> Tensor:
    end_prob = max(0, min(1, time_step / horizon)) # the subjective termination probability at each step
    with torch.no_grad():
        bag1 = get_recent1(sim, get_slot(sim.step_count))
        target = target_model.value(sim.observation, bag1) # the value after the block's last step
    targets = torch.zeros_like(sim.rewards) # (worlds, agents, block_size)
    for j in reversed(range(sim.block_size)):
        target = end_prob * sim.rewards[:, :, j] + (1 - end_prob) * target
        targets[:, :, j] = target
    return targets[:, :, ::stride] # (worlds, agents, samples), the discounted gain in score from every stride-th step

def get_loss(model: Bot, archive: Archive, bag1: Memory, target: Tensor) -> Tensor:
    return (target - model.value(archive, bag1)).square().mean()

def get_bag1(batch: Tensor) -> Memory: # the bag of level 1 that each sample had when it was played
    world, agent, sample = torch.unravel_index(batch, sim.rewards[:, :, ::stride].shape)
    step_count = sim.step_count - sim.block_size + sample * stride # the step each sample was observed at
    return get_bag(sim.memory1, world, agent, get_slot(step_count)) # (batch, summary_width, ...)

def get_samples(buffer: Tensor) -> Tensor:
    return buffer[:, :, ::stride].flatten(end_dim=2) # (samples, ...), every stride-th step, with worlds, agents and steps merged

def train_on_block() -> float:
    samples = Archive(
        observer=get_samples(sim.archive.observer),
        boundary=get_samples(sim.archive.boundary),
        stars=get_samples(sim.archive.stars),
        position=get_samples(sim.archive.position),
        time=get_samples(sim.archive.time),
    )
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
        loss = get_loss(model, batch_archive, get_bag1(batch), targets[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
    loss = total_loss / len(batches)
    r2 = 1 - loss / targets.var().item() # share of the targets' variance that the value explains
    return r2

reset(sim, torch.ones(sim.world_count, dtype=torch.bool))
log(f'start at epoch {epoch} | worlds: {world_count}, noise: {sim.noise}, hold: {sim.hold}, horizon: {horizon:.4f}')

print('Training...')
world_age = torch.randint(0, block_count, (sim.world_count,)) # blocks since each world was reset (staggered)
block = 0 # blocks played in the current epoch
net_total = 0.0
r2_total = 0.0
train_seconds = 0.0 # time spent on updates in the current epoch
epoch_start = time.perf_counter()
try:
    while True:
        step(sim)
        if sim.cursor == 0:
            train_start = time.perf_counter() 
            r2_total += train_on_block()
            train_seconds += time.perf_counter() - train_start 
            net_total += sim.rewards.mean().item() # points per second over the block
            world_age += 1
            done = world_age >= block_count
            full_share = (sim.charge >= 1).float().mean().item()
            reset(sim, done)
            world_age[done] = 0
            block += 1
            if block == epoch_size:
                epoch += 1
                play_seconds = time.perf_counter() - epoch_start - train_seconds # everything in the epoch that was not an update
                lean = sim.thrust.norm().item() / (sim.rewards.numel() * block) # 0 for no shared direction, 1 for one
                sim.thrust.zero_()
                message = f"epoch: {epoch} | horizon: {horizon:.4f}, full_share: {full_share:.4f}, net: {net_total / block:.4f}, "
                message += f"r2: {r2_total / block:.3f}, lean: {lean:.3f}, "
                message += f"play: {play_seconds:.1f}s, train: {train_seconds:.1f}s"
                log(message)
                if epoch >= burn_in and (epoch - burn_in) % epoch_count == 0:
                    target_model.load_state_dict(model.state_dict()) # the target model is refreshed every few epochs
                    horizon = min(horizon_max, horizon * horizon_growth) # the horizon is raised every few epochs
                save_checkpoint()
                block = 0
                net_total = 0.0
                r2_total = 0.0
                train_seconds = 0.0
                epoch_start = time.perf_counter() 
except KeyboardInterrupt:
    print('\nKeyboardInterrupt detected. Saving checkpoint...')
    save_checkpoint()
    print('Checkpoint saved.')
    raise