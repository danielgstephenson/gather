# Times the parts of a game step on this machine. It plays one world on the CPU as game.py does, from the same
# checkpoints, and writes nothing to disk. It needs no server and no players.
#   python measure.py          plays 40 seconds of game at the game's own pace
#   python measure.py 3000     plays that many steps instead
#   python measure.py 3000 fast  does not wait between steps. It is quicker, but the game itself waits between them

import os
os.environ.setdefault('GATHER_DEVICE', 'cpu')
import json, platform, sys, time
from collections import defaultdict
import torch
import simulation
from bot import Bot
from checkpoint import load_checkpoint
from config import *
from simulation import Simulation, step
from reset import reset

step_total = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
paced = 'fast' not in sys.argv[2:]
warm_up = 100 # steps played before any are counted

torch.set_num_threads(1) # as in game.py
sim = Simulation(world_count=1)
reset(sim, torch.ones(1, dtype=torch.bool))
epoch = {}
for kind, model in (('harvester', sim.harvester_model), ('attacker', sim.attacker_model)):
    checkpoint = load_checkpoint(kind, sim.device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'])
    epoch[kind] = None if checkpoint is None else checkpoint['epoch']

spent: defaultdict[str, float] = defaultdict(float) # seconds in each part during the step now being played

def timed(part: str, function):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        spent[part] += time.perf_counter() - start
        return result
    return wrapper

# Each of these is looked up by name when a step runs, so a timed copy can stand in for it.
Bot.think = timed('model', Bot.think) # the forward and backward pass, once for each kind
simulation.get_bags = timed('memory', simulation.get_bags)
simulation.remember = timed('memory', simulation.remember)
simulation.select = timed('observe', simulation.select)
simulation.observe = timed('observe', simulation.observe)
simulation.get_spawn = timed('respawn places', simulation.get_spawn)
simulation.record = timed('record', simulation.record)

def message(sim: Simulation) -> str: # what game.py sends after every step
    star_set = set(sim.star_ids.tolist())
    movers = [index for index in range(len(sim.orbs)) if index not in star_set]
    positions = [[round(x, 2), round(y, 2)] for x, y in sim.position[0, movers].tolist()]
    charges = [round(x, 3) for x in sim.charge[0].tolist()]
    scores = [round(x, 2) for x in sim.score[0].tolist()]
    return json.dumps({"type": "state", "positions": positions, "charges": charges, "scores": scores})

parts = ('model', 'memory', 'observe', 'respawn places', 'record', 'physics', 'message')
rows = [] # (kind of step, whole step, each part), in seconds
next_tick = time.perf_counter()
for index in range(step_total + warm_up):
    place = sim.step_count % choice_stride # the bots think on the first step of a cycle and observe on the last
    kind = 'think' if place == 0 else 'observe' if place == choice_stride - 1 else 'plain'
    spent.clear()
    start = time.perf_counter()
    step(sim)
    middle = time.perf_counter()
    message(sim)
    end = time.perf_counter()
    spent['message'] = end - middle
    spent['physics'] = (middle - start) - sum(spent[part] for part in parts[:5])
    if index >= warm_up:
        rows.append((kind, end - start, *[spent[part] for part in parts]))
    if paced:
        next_tick = max(next_tick + time_step, end - 0.25)
        time.sleep(max(0.0, next_tick - end))

def forward_only() -> float: # the forward pass alone, for both kinds, to set against the model's time above
    inputs = [(model, simulation.select(sim.observation, kind), simulation.get_bags(sim, kind))
              for model, kind in ((sim.harvester_model, sim.is_harvester), (sim.attacker_model, sim.is_attacker))]
    start = time.perf_counter()
    with torch.no_grad():
        for model, archive, bags in inputs:
            model.value(archive, *bags)
    return time.perf_counter() - start
forward = sorted(forward_only() for _ in range(30))[15]

ms = 1000.0
def spread(values: list[float]) -> str:
    values = sorted(values)
    pick = lambda share: values[min(len(values) - 1, int(share * len(values)))] * ms
    return f'{pick(0.5):6.1f} {pick(0.95):6.1f} {pick(0.99):6.1f} {values[-1] * ms:6.1f}'

print(f'\n{platform.platform()}, {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores')
print(f'python {platform.python_version()}, torch {torch.__version__}, device {sim.device}, 1 thread')
print(f'models: harvester epoch {epoch["harvester"]}, attacker epoch {epoch["attacker"]}')
print(f'{step_total} steps, {"at the pace of the game" if paced else "as fast as they will go"}\n')
print('the whole step, in ms          median    95%    99% longest')
labels = {'think': 'steps on which the bots think', 'observe': 'steps on which they observe',
          'plain': 'all other steps'}
for kind, label in labels.items():
    print(f'  {label:<29}{spread([row[1] for row in rows if row[0] == kind])}')
cycle = choice_stride * time_step # seconds of game between two thoughts
cycles = step_total / choice_stride
print(f'\ntime in each part over one cycle of {choice_stride} steps ({cycle * ms:.0f} ms of game)')
total = sum(row[1] for row in rows) / cycles
for position, part in enumerate(parts):
    amount = sum(row[2 + position] for row in rows) / cycles
    note = f'   the forward pass alone is about {forward * ms:.1f} ms' if part == 'model' else ''
    print(f'  {part:<16}{amount * ms:6.1f} ms {amount / total:5.0%}{note}')
print(f'  {"all":<16}{total * ms:6.1f} ms, which is {total / cycle:.0%} of one core')
