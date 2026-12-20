# Checks the whole loop under a global turn: two simulations that differ only by a turn of every orb are played
# side by side, and the second should stay the turned copy of the first.
# Run it with no arguments: python test_turn.py
#
# The physics is chaotic, so a rounding difference grows with time and a few worlds drift apart.
# The checks therefore ask that nearly all worlds stay matched, and the table shows how the match decays.

import math
import torch
from torch import Tensor
from config import *
from equivariance import turn
from reset import reset
from simulation import Simulation, step
from test_observe import turn_simulation, turn_tokens

world_count = 200
step_total = 300 # long enough for six level 1 memories and one level 2 memory to be written and recalled
failures = []

def check(name: str, passed: bool):
    print(('ok      ' if passed else 'FAILED  ') + name)
    if not passed: failures.append(name)

def build() -> Simulation: # the same simulation every time: the same worlds, the same bot
    torch.manual_seed(0)
    sim = Simulation(world_count, 50)
    reset(sim, torch.ones(world_count, dtype=torch.bool))
    sim.action_noise = 0.0 # a random action would not turn with the world
    for model in (sim.harvester_model, sim.attacker_model):
        for part in (model.recall2, model.recall3): # wake the layers that start at zero, so that memories take part
            for layer in (part.query_present_scalars, part.out_scalars, part.query_vectors, part.out_vectors):
                torch.nn.init.normal_(layer.weight, std=0.1)
        for head in (model.stop_head, model.thrust_head): # and advantages
            torch.nn.init.normal_(head.net[-1].weight, std=0.3)
    return sim

def shift(action: Tensor, eighths: int) -> Tensor: # a stop stays a stop, and a thrust moves along
    return torch.where(action == 0, 0, (action - 1 + eighths) % 8 + 1)

def turned(vectors: Tensor, angle: float) -> Tensor: # (..., 2) real, turned
    return turn_tokens(vectors, 0, angle, flagged=False)

def play(angle: float, eighths: int | None, report: bool = False) -> tuple[Simulation, Simulation]:
    first, second = build(), build()
    turn_simulation(second, angle) # every position and velocity
    if eighths is not None: second.action = shift(second.action, eighths) # and the action already in force
    for n in range(1, step_total + 1):
        for sim in (first, second):
            torch.manual_seed(1000 + n) # the same random draws in both: opportunities and ties
            step(sim)
        if report and n in (10, 50, 100, 200, 300):
            error = get_error(first, second, angle)
            print(f'  step {n:3d}: median error {error.median().item():.5f} units, '
                  f'within 0.01 units {(error < 0.01).float().mean().item():.3f}, '
                  f'within 1 unit {(error < 1).float().mean().item():.3f}')
    return first, second

def get_error(first: Simulation, second: Simulation, angle: float) -> Tensor: # (worlds,), the worst orb of each world
    return (second.position - turned(first.position, angle)).norm(dim=-1).amax(dim=1)

for eighths in (3, 1):
    angle = eighths * math.pi / 4
    print(f'{eighths} eighths of a turn')
    first, second = play(angle, eighths, report=True)
    error = get_error(first, second, angle)
    matched = error < 1 # (worlds,)
    check('positions: nearly every world is still the turned copy', bool(matched.float().mean() > 0.95))
    check('positions: the usual error is far below a unit', bool(error.median() < 0.01))
    speed_error = (second.velocity - turned(first.velocity, angle)).norm(dim=-1).amax(dim=1)
    check('velocities: turned in the matched worlds', bool(speed_error[matched].median() < 0.01))
    same = (second.action == shift(first.action, eighths)).all(dim=1)
    check('actions: the thrust in force has moved along with the turn', bool(same.float().mean() > 0.98))
    check('actions: both stops and thrusts are in use',
          bool((first.action == 0).any()) and bool((first.action > 0).any()))
    score_error = (second.score - first.score)[matched].abs().max()
    charge_error = (second.charge - first.charge)[matched].abs().max()
    check('scores and charges: the same in the matched worlds', bool(score_error < 1e-2) and bool(charge_error < 1e-2))
    close_worlds = error < 0.01 # where rounding has not yet grown
    rings = (('level 1', first.memories1, second.memories1), ('level 2', first.memories2, second.memories2))
    for name, ring1, ring2 in rings:
        written = ~ring1.hidden[0, 0] # (memory_size,), the slots written so far
        expected = turn(ring1.summaries, angle)
        scalar_error = (ring2.summaries.scalars - expected.scalars)[close_worlds][:, :, written].abs().max()
        vector_error = (ring2.summaries.vectors - expected.vectors)[close_worlds][:, :, written].abs().max()
        place_error = (ring2.position - turned(ring1.position, angle))[close_worlds][:, :, written].abs().max()
        check(f'memories, {name}: {int(written.sum())} written, the same scalars and turned vectors and places',
              bool(scalar_error < 0.05) and bool(vector_error < 0.05) and bool(place_error < 0.05))
        check(f'memories, {name}: the vectors are not small, so the turn is a real test',
              bool(ring1.summaries.vectors[:, :, written].abs().mean() > 0.1))

# the checks must be able to fail
print('controls')
first, second = play(3 * math.pi / 4, None)
same = (second.action == shift(first.action, 3)).all(dim=1)
check('a world turned without its action in force soon stops matching', bool(same.float().mean() < 0.9)
      or bool((get_error(first, second, 3 * math.pi / 4) < 1).float().mean() < 0.9))
first, second = play(0.3, 0)
check('a turn that is not a number of eighths does not give a turned copy',
      bool((get_error(first, second, 0.3) < 1).float().mean() < 0.5))
first, second = play(0.0, 0)
check('with no turn the two simulations are identical', bool((first.position == second.position).all()))

print(f'\n{len(failures)} failed' if failures else '\nall passed')
