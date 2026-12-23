# Times the parts of a game step on this machine. It plays one world on the CPU as game.py does, from the same
# checkpoints, with the bots thinking in their own thread. It writes nothing to disk and needs no server or players.
#   python measure.py          plays 40 seconds of game at the game's own pace
#   python measure.py 3000     plays that many steps instead
#   python measure.py 3000 fast  does not wait between steps. It is quicker, but the game itself waits between them

import os
os.environ.setdefault('GATHER_DEVICE', 'cpu')
import json, platform, sys, time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
import torch
import simulation
from checkpoint import load_checkpoint
from config import *
from simulation import Simulation, step
from reset import reset

step_total = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
paced = 'fast' not in sys.argv[2:]
warm_up = 100 # steps played before any are counted

torch.set_num_threads(1) # as in game.py
sim = Simulation(world_count=1)
sim.worker = ThreadPoolExecutor(max_workers=1) # as in game.py
reset(sim, torch.ones(1, dtype=torch.bool))
epoch = {}
for kind, model in (('harvester', sim.harvester_model), ('attacker', sim.attacker_model)):
    checkpoint = load_checkpoint(kind, sim.device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'])
    epoch[kind] = None if checkpoint is None else checkpoint['epoch']

spent: defaultdict[str, float] = defaultdict(float) # seconds in each part, in the main thread, during the current step
thoughts: list[float] = [] # seconds each thought took in its own thread, from beginning to done

def timed(part: str, function):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        spent[part] += time.perf_counter() - start
        return result
    return wrapper

def timed_ponder(function):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        thoughts.append(time.perf_counter() - start)
        return result
    return wrapper

# Each of these is looked up by name when a step runs, so a timed copy can stand in for it.
simulation.ponder = timed_ponder(simulation.ponder) # the forward and backward pass of both kinds, in the worker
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

parts = ('waiting for a thought', 'memory', 'observe', 'respawn places', 'record', 'physics', 'message')
rows = [] # (kind of step, whole step, each part), in seconds
late = 0 # thoughts that were not done when their choices were due
next_tick = time.perf_counter()
for index in range(step_total + warm_up):
    place = sim.step_count % choice_stride
    kinds = {0: 'begin', think_delay: 'effect', choice_stride - 1: 'observe'} # what happens at each place in a cycle
    kind = kinds.get(place, 'plain')
    spent.clear()
    start = time.perf_counter()
    if place == think_delay and isinstance(sim.thought, Future): # the step would wait here itself
        late += not sim.thought.done() and index >= warm_up
        sim.thought.result()
        spent['waiting for a thought'] = time.perf_counter() - start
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
thoughts = thoughts[warm_up // choice_stride:]

ms = 1000.0
def spread(values: list[float]) -> str:
    values = sorted(values)
    pick = lambda share: values[min(len(values) - 1, int(share * len(values)))] * ms
    return f'{pick(0.5):6.1f} {pick(0.95):6.1f} {pick(0.99):6.1f} {values[-1] * ms:6.1f}'

print(f'\n{platform.platform()}, {platform.processor() or platform.machine()}, {os.cpu_count()} logical cores')
print(f'python {platform.python_version()}, torch {torch.__version__}, device {sim.device}, 1 thread and a worker')
print(f'models: harvester epoch {epoch["harvester"]}, attacker epoch {epoch["attacker"]}')
print(f'{step_total} steps, {"at the pace of the game" if paced else "as fast as they will go"}')
allowed = think_delay * time_step * ms
print(f'a choice takes effect {think_delay} steps after the bots begin to think, which allows {allowed:.0f} ms\n')
print(f'{"the whole step, in ms":<40}median    95%    99% longest')
labels = {'begin': 'steps on which the bots begin to think', 'effect': 'steps on which choices take effect',
          'observe': 'steps on which they observe', 'plain': 'all other steps'}
for kind, label in labels.items():
    print(f'  {label:<38}{spread([row[1] for row in rows if row[0] == kind])}')
print(f'\n{"a thought, from beginning to done":<40}{spread(thoughts)}')
print(f'  {late} of {len(thoughts)} were not done when their choices were due')
cycle = choice_stride * time_step # seconds of game between two thoughts
cycles = step_total / choice_stride
print(f'\ntime in each part over one cycle of {choice_stride} steps ({cycle * ms:.0f} ms of game)')
thinking = sum(thoughts) / len(thoughts)
total = sum(row[1] for row in rows) / cycles
print(f'  {"thinking, in the worker":<24}{thinking * ms:6.1f} ms')
for position, part in enumerate(parts):
    amount = sum(row[2 + position] for row in rows) / cycles
    print(f'  {part:<24}{amount * ms:6.1f} ms')
print(f'  {"all the steps":<24}{total * ms:6.1f} ms')
print(f'the game uses at most {(total + thinking) / cycle:.0%} of one core')
