import os
import time
import torch
import shutil
import copy
from pathlib import Path
from torch import Tensor
from typing import Any
from config import world_count, block_size, batch_size, block_count, epoch_size, time_step, \
    horizon_start, horizon_max, horizon_step, burn_in, target_interval, horizon_interval, choice_stride
from model import Bot, checkpoint_path, checkpoint_stem, load_checkpoint
from observe import Archive
from simulation import Simulation, step
from reset import reset
from memory import Bag, get_bags

log_path = Path(__file__).parent / 'train.log'
log_file = open(log_path, 'a', buffering=1) # append, so the record survives restarts
def log(message: str):
    log_file.write(message + '\n')

epoch = 0
horizon = horizon_start # the expected horizon (in seconds)

learning_rate = 1e-3 # while the horizon climbs
learning_rate_min = 1e-5 # where the rate settles
learning_rate_half_life = 100 # epochs for the rate to halve, once the horizon is at its maximum

sim = Simulation(world_count,block_size)
target_model = sim.model # acts in the simulation and values the tail, refreshed every epoch
model = copy.deepcopy(target_model) # the model being trained
opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=True)

raises = round((horizon_max - horizon_start) / horizon_step) # the number of times the horizon is raised
decay_start = burn_in + horizon_interval * (raises - 1) # the epoch at which the horizon reaches its maximum

def set_learning_rate(): # held while the horizon climbs, then halved every half-life, down to the minimum
    halvings = max(0, epoch - decay_start) / learning_rate_half_life
    for group in opt.param_groups:
        group['lr'] = max(learning_rate_min, learning_rate * 0.5 ** halvings)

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
    for group in opt.param_groups: # the saved state carries the old rate
        group['fused'] = True
    epoch = checkpoint['epoch']
    horizon = checkpoint['horizon']
    target_model.load_state_dict(checkpoint.get('target_model', checkpoint['model']))
if checkpoint is None:
    save_checkpoint()

set_learning_rate()

def get_targets() -> Tensor:
    end_prob = max(0, min(1, time_step / horizon)) # the subjective termination probability at each step
    with torch.no_grad():
        target = target_model.Q(sim.observation, *get_bags(sim), sim.action) # after the block's last step
    targets = torch.zeros_like(sim.rewards) # (worlds, agents, block_size)
    for j in reversed(range(sim.block_size)):
        target = end_prob * sim.rewards[:, :, j] + (1 - end_prob) * target
        targets[:, :, j] = target
    return targets # the discounted gain in score from every step

def get_losses(model: Bot, archive: Archive, bag1: Bag, bag2: Bag, action: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    summary = model.summarize(archive, bag1, bag2) # (batch, embed_size)
    value = model.judge(summary) # (batch,)
    advantage = model.advantage(summary).gather(-1, action[:, None]).squeeze(-1) # (batch,), of the action in force
    value_loss = (target - value).square().mean() # the value alone, as before
    action_loss = (target - value.detach() - advantage).square().mean() # what the action adds, the value left as it is
    return value_loss, action_loss

def get_batch_bags(steps: Tensor) -> tuple[Bag, Bag]: # the bags each sample had when it was played
    world, agent, step = torch.unravel_index(steps, sim.rewards.shape)
    step_count = sim.step_count - sim.block_size + step # the step each sample was observed at
    return sim.memory1.read(world, agent, step_count), sim.memory2.read(world, agent, step_count)

def get_samples(buffer: Tensor, steps: Tensor) -> Tensor:
    return buffer.flatten(end_dim=2)[steps] # (samples, ...), with worlds, agents and steps merged

def train_on_block() -> float:
    steps = sim.opportunities.flatten().nonzero().squeeze(-1) # (samples,), the steps at which the bot could choose
    samples = Archive(
        observer=get_samples(sim.archive.observer, steps),
        boundary=get_samples(sim.archive.boundary, steps),
        stars=get_samples(sim.archive.stars, steps),
        position=get_samples(sim.archive.position, steps),
        time=get_samples(sim.archive.time, steps),
    )
    targets = get_targets().flatten()[steps] # (samples,)
    actions = sim.actions.flatten()[steps] # (samples,), the action in force at each
    value_total, action_total = 0.0, 0.0
    batches = torch.randperm(targets.shape[0]).split(batch_size)
    for batch in batches:
        batch_archive = Archive(
            observer=samples.observer[batch],
            boundary=samples.boundary[batch],
            stars=samples.stars[batch],
            position=samples.position[batch],
            time=samples.time[batch],
        )
        bags = get_batch_bags(steps[batch])
        value_loss, action_loss = get_losses(model, batch_archive, *bags, actions[batch], targets[batch])
        opt.zero_grad()
        (value_loss + action_loss).backward()
        opt.step()
        value_total += value_loss.item()
        action_total += action_loss.item()
    r2 = 1 - value_total / (targets.var().item() * len(batches)) # share of the targets' variance the value explains
    return r2

reset(sim, torch.ones(sim.world_count, dtype=torch.bool))
log(f'start at epoch {epoch} | worlds: {world_count}, noise: {sim.action_noise}, hold: {sim.hold_time}, '
    f'horizon: {horizon:.4f}')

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
            r2 = train_on_block()
            r2_total += r2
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
                choices = sim.rewards.numel() * block / choice_stride # the number of times a bot thought in the epoch
                lean = sim.thrust.norm().item() / choices # 0 for no shared direction, 1 for one
                sim.thrust.zero_()
                message = f"epoch: {epoch} | horizon: {horizon:.4f}, full_share: {full_share:.4f}, net: {net_total / block:.4f}, "
                message += f"r2: {r2_total / block:.3f}, lean: {lean:.3f}, "
                message += f"lr: {opt.param_groups[0]['lr']:.1e}, "
                message += f"play: {play_seconds:.1f}s, train: {train_seconds:.1f}s"
                log(message)
                if epoch >= burn_in and (epoch - burn_in) % target_interval == 0:
                    target_model.load_state_dict(model.state_dict()) # the target model is refreshed every few epochs
                if epoch >= burn_in and (epoch - burn_in) % horizon_interval == 0:
                    horizon = min(horizon_max, horizon + horizon_step) # the horizon is raised every few epochs
                set_learning_rate()
                save_checkpoint()
                block = 0
                net_total = 0.0
                r2_total = 0.0
                gain_total = 0.0
                train_seconds = 0.0
                epoch_start = time.perf_counter() 
except KeyboardInterrupt:
    print('\nKeyboardInterrupt detected. Saving checkpoint...')
    save_checkpoint()
    print('Checkpoint saved.')
    raise