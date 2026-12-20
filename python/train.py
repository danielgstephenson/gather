import time
import torch
import copy
from typing import Any
from pathlib import Path
from torch import Tensor
from config import *
from bot import Bot
from checkpoint import checkpoint_path, load_checkpoint, save_checkpoint
from observe import Archive, select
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

class Learner: # what trains one kind of agent: the model being trained, its target model and its optimiser
    def __init__(self, name: str, target_model: Bot, kind: Tensor):
        self.name = name # 'harvester' or 'attacker', for the log and the checkpoint
        self.kind = kind # (agents,), true for the agents of this kind
        self.target_model = target_model # acts in the simulation and values the tail, refreshed every few epochs
        self.model = copy.deepcopy(target_model) # the model being trained
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, fused=True)
    def get_state(self) -> dict[str, Any]: # what a checkpoint keeps
        models = {'model': self.model.state_dict(), 'target_model': self.target_model.state_dict()}
        return {**models, 'opt': self.opt.state_dict()}
    def load_state(self, state: dict[str, Any]):
        self.model.load_state_dict(state['model'])
        self.target_model.load_state_dict(state['target_model'])
        self.opt.load_state_dict(state['opt'])
        for group in self.opt.param_groups: # the saved state carries the old rate
            group['fused'] = True

sim = Simulation(world_count,block_size)
learners = [
    Learner('harvester', sim.harvester_model, sim.is_harvester),
    Learner('attacker', sim.attacker_model, sim.is_attacker)]

raises = round((horizon_max - horizon_start) / horizon_step) # the number of times the horizon is raised
decay_start = burn_in + horizon_interval * (raises - 1) # the epoch at which the horizon reaches its maximum

def set_learning_rate(): # held while the horizon climbs, then halved every half-life, down to the minimum
    halvings = max(0, epoch - decay_start) / learning_rate_half_life
    for learner in learners:
        for group in learner.opt.param_groups:
            group['lr'] = max(learning_rate_min, learning_rate * 0.5 ** halvings)

def save(): # one checkpoint for both kinds
    states = {learner.name: learner.get_state() for learner in learners}
    save_checkpoint({**states, 'epoch': epoch, 'horizon': horizon})

checkpoint = load_checkpoint(sim.device)
if checkpoint is not None:
    print(f'Loaded checkpoint from {checkpoint_path}')
    for learner in learners:
        learner.load_state(checkpoint[learner.name])
    epoch = checkpoint['epoch']
    horizon = checkpoint['horizon']
if checkpoint is None:
    save()

set_learning_rate()

def get_targets() -> Tensor:
    end_prob = max(0, min(1, time_step / horizon)) # the subjective termination probability at each step
    target = torch.zeros_like(sim.score) # (worlds, agents), after the block's last step
    with torch.no_grad():
        for learner in learners: # each kind is valued by its own target model
            kind = learner.kind
            archive, bags = select(sim.observation, kind), get_bags(sim, kind)
            target[:, kind] = learner.target_model.Q(archive, *bags, sim.action[:, kind])
    targets = torch.zeros_like(sim.rewards) # (worlds, agents, block_size)
    for j in reversed(range(sim.block_size)):
        target = end_prob * sim.rewards[:, :, j] + (1 - end_prob) * target
        targets[:, :, j] = target
    return targets # the discounted gain in score from every step

def get_losses(model: Bot, archive: Archive, bag1: Bag, bag2: Bag, action: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    summary = model.summarize(archive, bag1, bag2) # a bundle, (batch, ...)
    value = model.judge(summary) # (batch,)
    advantage = model.advantage(summary).gather(-1, action[:, None]).squeeze(-1) # (batch,), of the action in force
    value_loss = (target - value).square().mean() # the value alone, as before
    action_loss = (target - value.detach() - advantage).square().mean() # what the action adds, the value left as it is
    return value_loss, action_loss

def get_batch_bags(steps: Tensor) -> tuple[Bag, Bag]: # the bags each sample had when it was played
    world, agent, step = torch.unravel_index(steps, sim.rewards.shape)
    step_count = sim.step_count - sim.block_size + step # the step each sample was observed at
    return sim.memories1.read(world, agent, step_count), sim.memories2.read(world, agent, step_count)

def get_samples(buffer: Tensor, steps: Tensor) -> Tensor:
    return buffer.flatten(end_dim=2)[steps] # (samples, ...), with worlds, agents and steps merged

# train updates one kind's model on that kind's samples. targets is (worlds, agents, block_size)
def train(learner: Learner, targets: Tensor) -> float:
    opportunities = sim.opportunities & learner.kind[None, :, None] # where an agent of this kind could choose
    steps = opportunities.flatten().nonzero().squeeze(-1) # (samples,), those steps
    samples = Archive(*(get_samples(buffer, steps) for buffer in sim.archive)) # every field, at those steps
    targets = targets.flatten()[steps] # (samples,)
    actions = sim.actions.flatten()[steps] # (samples,), the action in force at each
    value_total, action_total = 0.0, 0.0
    batches = torch.randperm(targets.shape[0]).split(batch_size)
    for batch in batches:
        batch_archive = Archive(*(field[batch] for field in samples))
        bags = get_batch_bags(steps[batch])
        value_loss, action_loss = get_losses(learner.model, batch_archive, *bags, actions[batch], targets[batch])
        learner.opt.zero_grad()
        (value_loss + action_loss).backward()
        learner.opt.step()
        value_total += value_loss.item()
        action_total += action_loss.item()
    r2 = 1 - value_total / (targets.var().item() * len(batches)) # share of the targets' variance the value explains
    return r2

def train_on_block() -> list[float]: # the r2 of each kind
    targets = get_targets() # (worlds, agents, block_size)
    return [train(learner, targets) for learner in learners]

# get_rate gives how often something happens to one kind of agent, per bot of that kind per minute.
# Inputs: events (worlds, agents, block_size), true where it happened, and kind (agents,), true for that kind
def get_rate(events: Tensor, kind: Tensor) -> float:
    return events[:, kind].float().mean().item() * 60 / time_step

reset(sim, torch.ones(sim.world_count, dtype=torch.bool))
log(f'start at epoch {epoch} | worlds: {world_count}, noise: {sim.action_noise}, hold: {sim.hold_time}, '
    f'horizon: {horizon:.4f}')

print('Training...')
world_age = torch.randint(0, block_count, (sim.world_count,)) # blocks since each world was reset (staggered)
block = 0 # blocks played in the current epoch
r2_total = [0.0 for _ in learners] # one for each kind
star_total = 0.0 # stars collected, per harvester per minute
kill_total = 0.0 # harvesters killed, per attacker per minute
harvester_death_total = 0.0 # deaths per harvester per minute, at the blade of any other agent
attacker_death_total = 0.0 # deaths per attacker per minute
train_seconds = 0.0 # time spent on updates in the current epoch
epoch_start = time.perf_counter()
try:
    while True:
        step(sim)
        if sim.cursor == 0:
            train_start = time.perf_counter() 
            r2_total = [total + r2 for total, r2 in zip(r2_total, train_on_block())]
            train_seconds += time.perf_counter() - train_start 
            gained = sim.rewards > 0 # (worlds, agents, block_size), a star for a harvester and a kill for an attacker
            star_total += get_rate(gained, sim.is_harvester)
            kill_total += get_rate(gained, sim.is_attacker)
            harvester_death_total += get_rate(sim.deaths, sim.is_harvester)
            attacker_death_total += get_rate(sim.deaths, sim.is_attacker)
            world_age += 1
            done = world_age >= block_count
            full_share = (sim.charge >= 1).float().mean().item()
            reset(sim, done)
            world_age[done] = 0
            block += 1
            if block == epoch_size:
                epoch += 1
                play_seconds = time.perf_counter() - epoch_start - train_seconds # everything in the epoch that was not an update
                message = f"epoch: {epoch} | horizon: {horizon:.0f}, "
                message += f"stars: {star_total / block:.2f}, kills: {kill_total / block:.2f}, "
                message += f"harvester deaths: {harvester_death_total / block:.2f}, "
                message += f"attacker deaths: {attacker_death_total / block:.2f}, "
                for learner, total in zip(learners, r2_total):
                    message += f"{learner.name} r2: {total / block:.3f}, "
                message += f"lr: {learners[0].opt.param_groups[0]['lr']:.1e}, "
                message += f"play: {play_seconds:.1f}s, train: {train_seconds:.1f}s"
                log(message)
                if epoch >= burn_in and (epoch - burn_in) % target_interval == 0:
                    for learner in learners: # the target models are refreshed together, every few epochs
                        learner.target_model.load_state_dict(learner.model.state_dict())
                if epoch >= burn_in and (epoch - burn_in) % horizon_interval == 0:
                    horizon = min(horizon_max, horizon + horizon_step) # the horizon is raised every few epochs
                set_learning_rate()
                save()
                block = 0
                r2_total = [0.0 for _ in learners]
                star_total = 0.0
                kill_total = 0.0
                harvester_death_total = 0.0
                attacker_death_total = 0.0
                train_seconds = 0.0
                epoch_start = time.perf_counter() 
except KeyboardInterrupt:
    print('\nKeyboardInterrupt detected. Saving checkpoint...')
    save()
    print('Checkpoint saved.')
    raise
