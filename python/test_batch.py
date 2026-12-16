import time
import torch
from config import world_count, block_size, device
from simulation import Simulation, step
from reset import reset
from observe import Archive
from memory import Bag, get_bags

worlds = world_count # the play timings scale with this; the batch timings do not
sim = Simulation(worlds, block_size)
model = sim.model
for recall in (model.recall2, model.recall3): # a fresh recall returns zero, so give its last layer some weight
    torch.nn.init.normal_(recall.out.weight, std=0.02)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
reset(sim, torch.ones(worlds, dtype=torch.bool))

def clock(run, repeats: int = 20) -> float: # milliseconds per call, after one call to warm up
    run()
    if device.type == 'cuda': torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats): run()
    if device.type == 'cuda': torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / repeats

def show(name: str, ms: float, per_block: bool = False):
    print(f'  {name:45s} {ms:7.2f} ms' + (f' {ms * block_size / 1000:6.1f} s' if per_block else ''))

for _ in range(4 * block_size): step(sim) # fill the block's buffers and both rings

print(f'play, {worlds} worlds: milliseconds per step, and seconds per {block_size} steps')
bags = get_bags(sim)
def recall_only():
    with torch.no_grad():
        summary1 = model.encode1(sim.observation)
        model.recall(sim.observation, summary1, *bags)
show('read both bags', clock(lambda: get_bags(sim)), True)
show('think, given the bags', clock(lambda: model.think(sim.observation, *bags)), True)
show('of which level 1 and both recalls, no slope', clock(recall_only), True)
show('whole step', clock(lambda: step(sim), repeats=100), True)

print('choosing for only some of the bots: milliseconds per step, and seconds per block')
def pick(few): # the observations and bags of a few bots
    return Archive(*(field[few] for field in sim.observation)), [Bag(*(field[few] for field in bag)) for bag in bags]
for count in (160, 1600, 16000):
    few = torch.randperm(worlds)[:count] # with one agent per world, a bot's row in a bag is its world
    observation, small = pick(few)
    show(f'pick out {few.shape[0]} bots', clock(lambda: pick(few)), True)
    show(f'think for {few.shape[0]} bots', clock(lambda: model.think(observation, *small)), True)

samples = Archive(*(buffer.flatten(end_dim=2) for buffer in sim.archive)) # (samples, ...)
total = samples.observer.shape[0]
targets = torch.randn(total)
shape = sim.rewards.shape # (worlds, agents, block_size)
def gather(batch): return Archive(*(field[batch] for field in samples))
def read(batch):
    world, agent, sample = torch.unravel_index(batch, shape)
    step_count = sim.step_count - sim.block_size + sample
    return sim.memory1.read(world, agent, step_count), sim.memory2.read(world, agent, step_count)
def loss_of(batch): return (targets[batch] - model.value(gather(batch), *read(batch))).square().mean()
def update(batch):
    loss = loss_of(batch)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()

for size in (250, 1000, 4000):
    batch = torch.randperm(total)[:size]
    archive, (bag1, bag2) = gather(batch), read(batch)
    position, moment = archive.position, archive.time
    with torch.no_grad():
        summary1 = model.encode1(archive)
        sum2 = summary1 + model.recall2(summary1, bag1, position, moment)
    forward = clock(lambda: loss_of(batch))
    print(f'train, batch of {size}: milliseconds per batch')
    show('whole update', clock(lambda: update(batch)))
    show('gather the archive', clock(lambda: gather(batch)))
    show('read both bags', clock(lambda: read(batch)))
    show('level 1, forward', clock(lambda: model.encode1(archive)))
    show('recall 2, forward', clock(lambda: model.recall2(summary1, bag1, position, moment)))
    show('recall 3, forward', clock(lambda: model.recall3(sum2, bag2, position, moment)))
    show('head, forward', clock(lambda: model.judge(sum2)))
    show('gather, read and forward together', forward)
    show('backward', clock(lambda: loss_of(batch).backward()) - forward)
    show('optimiser step', clock(lambda: opt.step()))
