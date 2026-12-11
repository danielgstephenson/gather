import os
import torch
from torch import Tensor
from typing import Any
from model import BotModel, checkpoint_path, load_checkpoint
from observe import Observation
from simulation import Simulation, step
from reset import restart

world_count = 10_000
block_size = 600
horizon = 300
game_blocks = 1
epoch = 0
stride = 5
batch_size = 2500

sim = Simulation(world_count,block_size)
model = sim.model
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

def get_tail_values() -> Tensor:
    values = []
    with torch.no_grad():
        for worlds in torch.arange(sim.world_count).split(1000): # a few worlds at a time, to limit memory
            tail = Observation(
                own=sim.observations.own[worlds, :, horizon::stride], # what each agent saw at the end of its window
                boundary=sim.observations.boundary[worlds, :, horizon::stride],
                stars=sim.observations.stars[worlds, :, horizon::stride]
            )
            values.append(model.value(tail))
    return torch.cat(values) # (worlds, agents, entries), the value at the end of each window

expected_horizon = 300
p = max(0, min(1, 1/expected_horizon))
def get_targets() -> Tensor:
    entry_count = sim.block_size - horizon # entries that can be trained
    target = get_tail_values() # (worlds, agents, entries), bootstrap on the value for the tail
    for j in reversed(range(horizon)):
        target = sim.rewards[:, :, j:j + entry_count:stride] + (1 - p) * target
    return target # (worlds, agents, entries), the discounted gain in score, for every stride-th entry

def save_checkpoint():
    checkpoint: dict[str, Any] = {
        'model': model.state_dict(),
        'opt': opt.state_dict(),
        'epoch': epoch,
        'token_sizes': model.token_sizes
    }
    temp_path = checkpoint_path + '.tmp'
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, checkpoint_path)

checkpoint = load_checkpoint(model, sim.device)
if checkpoint is not None:
    print(f'Loaded checkpoint from {checkpoint_path}')
    opt.load_state_dict(checkpoint['opt'])
    epoch = checkpoint['epoch']
if checkpoint is None:
    save_checkpoint()

def get_loss(model: BotModel, observation: Observation, target: Tensor) -> Tensor:
    return (target - model.value(observation)).square().mean()

def get_samples(buffer: Tensor, entry_count: int) -> Tensor:
    trained = buffer[:, :, :entry_count:stride] # (worlds, agents, entries, ...), every stride-th entry that can be trained
    return trained.flatten(end_dim=2) # (samples, ...), worlds, agents and entries merged

def train_on_block() -> float:
    entry_count = sim.block_size - horizon # entries that can be trained
    observations = Observation(
        own=get_samples(sim.observations.own, entry_count), # (samples, 7)
        boundary=get_samples(sim.observations.boundary, entry_count), # (samples, 1, 3)
        stars=get_samples(sim.observations.stars, entry_count) # (samples, star_view_count, 4)
    )
    targets = get_targets().flatten() # (samples,), already strided
    total = 0.0
    batches = torch.randperm(targets.shape[0]).split(batch_size)
    for batch in batches:
        batch_observation = Observation(
            own=observations.own[batch], # (batch_size, 7)
            boundary=observations.boundary[batch], # (batch_size, 1, 3)
            stars=observations.stars[batch] # (batch_size, star_view_count, 4)
        )
        loss = get_loss(model, batch_observation, targets[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    return total / len(batches)

restart(sim, torch.ones(sim.world_count, dtype=torch.bool))

print('Training...')
age = torch.randint(0, game_blocks, (sim.world_count,)) # (worlds,)
try:
    while True:
        step(sim)
        if sim.cursor == 0:
            loss = train_on_block()
            age += 1
            done = age >= game_blocks # (worlds,)
            full_share = (sim.charge >= 1).float().mean().item()
            restart(sim, done)
            age[done] = 0
            epoch += 1
            save_checkpoint()
            print(f"epoch: {epoch} | full_share: {full_share:.4f}, loss: {loss:.3f}")
except KeyboardInterrupt:
    print('\nKeyboardInterrupt detected. Saving checkpoint...')
    save_checkpoint()
    print('Checkpoint saved.')
    raise