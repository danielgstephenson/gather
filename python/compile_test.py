# Tries compiling two parts of the game on this machine and times each against the ordinary way.
# It changes no file of the game and writes nothing to the python folder. PyTorch keeps what it compiles in a
# cache of its own, so a second run starts faster. It needs a C++ compiler: on Debian, sudo apt install g++
#   python compile_test.py

import os
os.environ.setdefault('GATHER_DEVICE', 'cpu')
import copy, platform, shutil, sys, time, warnings
import torch
from checkpoint import load_checkpoint
from simulation import Simulation, step, gather, push, collide, charge, pull, drift, integrate, respawn
from reset import reset

warnings.simplefilter('ignore')
torch.set_num_threads(1) # as in game.py
if shutil.which('g++') is None and shutil.which('c++') is None and shutil.which('cl') is None:
    sys.exit('no C++ compiler was found. On Debian: sudo apt install g++')

torch.manual_seed(0)
sim = Simulation(world_count=1)
reset(sim, torch.ones(1, dtype=torch.bool))
models = (sim.harvester_model, sim.attacker_model)
for kind, model in zip(('harvester', 'attacker'), models):
    checkpoint = load_checkpoint(kind, sim.device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'])
for _ in range(105):
    step(sim)

def physics(sim: Simulation): # the part of a step that moves the world
    push(sim)
    sim.measure()
    collide(sim)
    charge(sim)
    pull(sim)
    drift(sim)
    integrate(sim)
    cause = respawn(sim)
    sim.force.zero_()
    sim.kick.zero_()
    sim.shift.zero_()
    return cause

def clock(work, count: int) -> float: # milliseconds for one call, after one to warm up
    work()
    start = time.perf_counter()
    for _ in range(count):
        work()
    return 1000 * (time.perf_counter() - start) / count

print(f'\n{platform.platform()}, python {platform.python_version()}, torch {torch.__version__}')

# the physics
plain, compiled = copy.deepcopy(sim), copy.deepcopy(sim)
before = clock(lambda: physics(plain), 300)
start = time.perf_counter()
fast_physics = torch.compile(physics)
fast_physics(compiled)
ready = time.perf_counter() - start
after = clock(lambda: fast_physics(compiled), 300)
first, second = copy.deepcopy(sim), copy.deepcopy(sim) # the same world, played both ways
for _ in range(200):
    physics(first)
    fast_physics(second)
gap = (first.position - second.position).abs().max().item()
print(f'\nthe physics of one step')
print(f'  as now    {before:6.2f} ms')
print(f'  compiled  {after:6.2f} ms, {before / after:.1f} times faster, ready after {ready:.0f} s')
print(f'  after 200 steps played both ways, the worlds differ by at most {gap:.1e} units')

# the forward pass of the model, both kinds
insights = gather(sim)
def forward(values):
    with torch.no_grad():
        return [value(*insight) for value, insight in zip(values, insights)]
before = clock(lambda: forward([model.value for model in models]), 50)
start = time.perf_counter()
fast_values = [torch.compile(model.value) for model in models]
forward(fast_values)
ready = time.perf_counter() - start
after = clock(lambda: forward(fast_values), 50)
same = all(torch.allclose(a, b, atol=1e-5) for a, b in zip(forward([m.value for m in models]), forward(fast_values)))
print(f'\nthe forward pass of the model, both kinds')
print(f'  as now    {before:6.2f} ms')
print(f'  compiled  {after:6.2f} ms, {before / after:.1f} times faster, ready after {ready:.0f} s')
print(f'  the two give the same values: {same}')
