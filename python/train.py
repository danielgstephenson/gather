import time
import torch
import copy
from typing import Any
from pathlib import Path
from torch import Tensor
from config import *
from bot import Bot
from checkpoint import get_checkpoint_path, load_checkpoint, save_checkpoint
from observe import Archive, select
from simulation import Simulation, step
from reset import reset
from memory import Bag, get_bags

log_path = Path(__file__).parent / 'train.log'
log_file = open(log_path, 'a', buffering=1) # append, so the record survives restarts
def log(message: str):
    log_file.write(message + '\n')

train_harvesters = True # whether this run trains the harvesters. When it is off they only play, from their checkpoint
train_attackers = False # the same for the attackers

learning_rate = 1e-3 # while the horizon climbs
learning_rate_min = 1e-5 # where the rate settles
learning_rate_half_life = 100 # epochs for the rate to halve, once the horizon is at its maximum
raises = round((horizon_max - horizon_start) / horizon_step) # the number of times the horizon is raised
decay_start = burn_in + horizon_interval * (raises - 1) # the epoch at which the horizon reaches its maximum

sim = Simulation(world_count,block_size)

# A learner is one kind of agent with its models, its optimiser, and the epoch and horizon its training has reached.
# Each kind has its own checkpoint. A kind that is not being trained plays from its checkpoint and never saves.
class Learner:
    def __init__(self, name: str, target_model: Bot, kind: Tensor, training: bool):
        self.name = name # 'harvester' or 'attacker', for the log and the checkpoint
        self.kind = kind # (agents,), true for the agents of this kind
        self.training = training
        self.target_model = target_model # acts in the simulation and values the tail, refreshed every few epochs
        self.model = copy.deepcopy(target_model) # the model being trained
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, fused=True)
        self.epoch = 0
        self.horizon = horizon_start # the expected horizon (in seconds)
        checkpoint = load_checkpoint(name, sim.device)
        if checkpoint is not None:
            print(f'Loaded checkpoint from {get_checkpoint_path(name)}')
            self.model.load_state_dict(checkpoint['model'])
            playing = 'target_model' if training else 'model' # a kind that only plays uses what it has learned
            self.target_model.load_state_dict(checkpoint[playing])
            self.opt.load_state_dict(checkpoint['opt'])
            for group in self.opt.param_groups:
                group['fused'] = True
            self.epoch = checkpoint['epoch']
            self.horizon = checkpoint['horizon']
        elif training:
            self.save()
        self.set_learning_rate()
    def save(self):
        models = {'model': self.model.state_dict(), 'target_model': self.target_model.state_dict()}
        state = {**models, 'opt': self.opt.state_dict(), 'epoch': self.epoch, 'horizon': self.horizon}
        save_checkpoint(self.name, state)
    def set_learning_rate(self): # held while the horizon climbs, then halved every half-life, down to the minimum
        halvings = max(0, self.epoch - decay_start) / learning_rate_half_life
        self.learning_rate = max(learning_rate_min, learning_rate * 0.5 ** halvings)
        for group in self.opt.param_groups:
            group['lr'] = self.learning_rate
    def advance(self): # at the end of an epoch of training
        self.epoch += 1
        if self.epoch >= burn_in and (self.epoch - burn_in) % target_interval == 0:
            self.target_model.load_state_dict(self.model.state_dict()) # refreshed every few epochs
        if self.epoch >= burn_in and (self.epoch - burn_in) % horizon_interval == 0:
            self.horizon = min(horizon_max, self.horizon + horizon_step) # raised every few epochs
        self.set_learning_rate()
        self.save()

learners = [
    Learner('harvester', sim.harvester_model, sim.is_harvester, train_harvesters),
    Learner('attacker', sim.attacker_model, sim.is_attacker, train_attackers)]

# get_targets gives the discounted gain in score from every step, at one learner's horizon.
# Output: (worlds, agents, block_size), of which only the rows of the learner's kind are meaningful
def get_targets(learner: Learner) -> Tensor:
    end_prob = max(0, min(1, time_step / learner.horizon)) # the subjective termination probability at each step
    target = torch.zeros_like(sim.score) # (worlds, agents), after the block's last step
    kind = learner.kind
    with torch.no_grad():
        archive, bags = select(sim.observation, kind), get_bags(sim, kind)
        target[:, kind] = learner.target_model.Q(archive, *bags, sim.action[:, kind])
    targets = torch.zeros_like(sim.rewards) # (worlds, agents, block_size)
    for j in reversed(range(sim.block_size)):
        target = end_prob * sim.rewards[:, :, j] + (1 - end_prob) * target
        targets[:, :, j] = target
    return targets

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

# train updates one learner's model on its kind's samples from the block just played, and gives the r2 of its values
def train(learner: Learner) -> float:
    targets = get_targets(learner) # (worlds, agents, block_size)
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

# get_rate gives how often something happens to one kind of agent, per bot of that kind per minute.
# Inputs: events (worlds, agents, block_size), true where it happened, and kind (agents,), true for that kind
def get_rate(events: Tensor, kind: Tensor) -> float:
    return events[:, kind].float().mean().item() * 60 / time_step

reset(sim, torch.ones(sim.world_count, dtype=torch.bool))
def describe(learner: Learner) -> str:
    return f"{learner.name}: epoch {learner.epoch}, {'training' if learner.training else 'playing'}"
log(f'start | {describe(learners[0])} | {describe(learners[1])} | worlds: {world_count}, '
    f'noise: {sim.action_noise}, hold: {sim.hold_time}')

print('Training...')
world_age = torch.randint(0, block_count, (sim.world_count,)) # blocks since each world was reset (staggered)
block = 0 # blocks played in the current epoch
r2_total = [0.0 for _ in learners] # of each kind that is being trained
full_total = 0.0 # the share of stars that are full, seen at the end of each block
kill_total = 0.0 # harvesters killed, per attacker per minute
harvester_death_total = 0.0 # deaths per harvester per minute, from any cause
attacker_death_total = 0.0 # deaths per attacker per minute, at the blade of any other agent
cause_total = [0.0, 0.0] # deaths per harvester per minute by another harvester, by an attacker
train_seconds = 0.0 # time spent on updates in the current epoch
epoch_start = time.perf_counter()
try:
    while True:
        step(sim)
        if sim.cursor == 0:
            train_start = time.perf_counter() 
            for index, learner in enumerate(learners):
                if learner.training:
                    r2_total[index] += train(learner)
            train_seconds += time.perf_counter() - train_start 
            gained = sim.rewards > 0 # (worlds, agents, block_size), a kill for an attacker
            full_total += (sim.charge >= 1).float().mean().item() # over worlds and stars, before any world is reset
            kill_total += get_rate(gained, sim.is_attacker)
            dead = sim.deaths.any(dim=-1) # (worlds, agents, block_size), from any cause
            harvester_death_total += get_rate(dead, sim.is_harvester)
            attacker_death_total += get_rate(dead, sim.is_attacker)
            for cause in range(2):
                cause_total[cause] += get_rate(sim.deaths[..., cause], sim.is_harvester)
            world_age += 1
            done = world_age >= block_count
            reset(sim, done)
            world_age[done] = 0
            block += 1
            if block == epoch_size:
                play_seconds = time.perf_counter() - epoch_start - train_seconds # everything that was not an update
                for learner in learners:
                    if learner.training:
                        learner.advance()
                def pair(values: list[str]) -> str: # harvester, then attacker, with a dash for a kind not being trained
                    return ' '.join(value if learner.training else '-' for value, learner in zip(values, learners))
                epoch_text = ' '.join(str(learner.epoch) for learner in learners)
                horizon_text = ' '.join(f'{learner.horizon:.0f}' for learner in learners)
                r2_text = pair([f'{total / block:.3f}' for total in r2_total])
                rate_text = pair([f'{learner.learning_rate:.1e}' for learner in learners])
                causes_text = ' '.join(f'{total / block:.2f}' for total in cause_total) # harvester, attacker
                message = f"epoch: {epoch_text} | horizon: {horizon_text}, "
                message += f"full: {full_total / block:.2f}, kills: {kill_total / block:.2f}, "
                message += f"deaths: {harvester_death_total / block:.2f} {attacker_death_total / block:.2f}, "
                message += f"causes: {causes_text}, r2: {r2_text}, lr: {rate_text}, "
                message += f"play: {play_seconds:.1f}s, train: {train_seconds:.1f}s"
                log(message)
                block = 0
                r2_total = [0.0 for _ in learners]
                full_total = 0.0
                kill_total = 0.0
                harvester_death_total = 0.0
                cause_total = [0.0, 0.0]
                attacker_death_total = 0.0
                train_seconds = 0.0
                epoch_start = time.perf_counter() 
except KeyboardInterrupt:
    print('\nKeyboardInterrupt detected. Saving checkpoint...')
    for learner in learners:
        if learner.training:
            learner.save()
    print('Checkpoint saved.')
    raise
