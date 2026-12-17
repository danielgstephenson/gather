# Plays one saved model for whole lives and reports how it uses the stars.
# Run it with no arguments: python test_readout.py
# The settings are the variables below. The table is printed and also added to the end of readout.log.

import os
import time
import torch
from torch import Tensor
import simulation
from config import *
from reset import reset
from simulation import Simulation, step

backup = None # None for the run in checkpoints, or the name of a folder inside it such as 'backup 2026-12-16-F'
epoch = None # None for the latest checkpoint, or a number such as 200 for checkpoint.200.pt
world_count = 4000 # worlds played side by side in each run, one life each
runs = [ # each run is one column of the table: a name, the noise, and the memory hidden during play
    ('noise 0.2', 0.2, 'none'),
    ('noise 0', 0.0, 'none'),
    ('no level 3', 0.2, 'level3'),
    ('no memory', 0.2, 'all'),
]
here = os.path.dirname(os.path.abspath(__file__))
log_path = os.path.join(here, 'readout.log')
checkpoint_dir = os.path.join(here, 'checkpoints') if backup is None else os.path.join(here, 'checkpoints', backup)

life_steps = block_count * block_size
per_minute = 60 / time_step # steps in a minute
recent_steps = round(1.5 * charge_time / time_step) # a star collected this recently is counted as in use
gap_edges = torch.tensor([1.25, 1.5, 2.0, 4.0, 8.0]) * charge_time / time_step # steps between collections of one star
gap_names = ['under 1.25', '1.25 to 1.5', '1.5 to 2', '2 to 4', '4 to 8', 'over 8']
view_limits = [10, 20, 40, 60] # seconds
top = 8 # the largest number of stars given its own row

hidden = 'none' # set by each run: 'none', 'level3' or 'all'
get_bags = simulation.get_bags

def get_shown_bags(sim: Simulation): # the bags the bot reads, with the chosen levels hidden
    bag1, bag2 = get_bags(sim)
    if hidden in ('level3', 'all'): bag2 = bag2._replace(hidden=torch.ones_like(bag2.hidden))
    if hidden == 'all': bag1 = bag1._replace(hidden=torch.ones_like(bag1.hidden))
    return bag1, bag2

simulation.get_bags = get_shown_bags # step looks the name up in its own module

def play(state: dict[str, Tensor], noise: float) -> dict[str, str]: # one life in every world, as rows of the table
    torch.manual_seed(1) # every run starts from the same worlds
    sim = Simulation(world_count, block_size)
    sim.model.load_state_dict(state)
    reset(sim, torch.ones(world_count, dtype=torch.bool))
    sim.action_noise = noise
    agent = sim.agent_ids[0] # the read-out follows the first agent of each world
    stars = sim.star_ids
    star_count = len(stars)
    previous_charge = sim.charge.clone()
    known = torch.zeros(world_count, star_count, dtype=torch.bool) # stars each bot has collected from so far
    last_step = torch.full((world_count, star_count), -1) # the step of each star's last collection, -1 for never
    first_view = torch.full((world_count,), -1) # the step at which a star first came into view
    quarter_stars = torch.zeros(4) # collections in each quarter of the life
    known_stars = torch.zeros(star_count + 1) # collections while a bot knew that many stars
    known_steps = torch.zeros(star_count + 1, dtype=torch.long) # steps spent knowing that many stars, as whole numbers
    gap_total = torch.zeros(len(gap_names)) # collections by the time since that star's last collection
    late_stars = torch.zeros(world_count, star_count) # collections of each star in the second half of the life
    in_use_total = torch.zeros(()) # stars in use, summed over the checks in the second half
    in_use_checks = 0
    speed_total = torch.zeros(())
    boundary_total = torch.zeros(())
    for t in range(life_steps):
        step(sim)
        collected = (previous_charge >= 1) & (sim.charge < 1) # (worlds, stars), stars emptied on this step
        previous_charge = sim.charge.clone()
        count = collected.sum(dim=1).float() # (worlds,)
        known_count = known.sum(dim=1) # (worlds,), before this step's collections
        quarter_stars[4 * t // life_steps] += count.sum()
        known_stars.index_add_(0, known_count, count)
        known_steps += torch.bincount(known_count, minlength=star_count + 1)
        gap = (t - last_step)[collected & (last_step >= 0)].float() # steps since the same star was last collected
        gap_total += torch.bincount(torch.bucketize(gap, gap_edges), minlength=len(gap_names))
        last_step = torch.where(collected, t, last_step)
        known |= collected
        offset = sim.position[:, stars] - sim.position[:, agent, None] # (worlds, stars, 2)
        in_view = (offset.norm(dim=-1) - sim.collection_radius < view_radius).any(dim=1) # (worlds,), by the star's edge
        first_view = torch.where((first_view < 0) & in_view, t, first_view)
        speed_total += sim.velocity[:, agent].norm(dim=-1).mean()
        boundary_total += ((sim.world_radius - sim.position[:, agent].norm(dim=-1)) < view_radius).float().mean()
        if t >= life_steps // 2:
            late_stars += collected
            if t % 250 == 0:
                in_use = (last_step >= 0) & (t - last_step < recent_steps) # (worlds, stars)
                in_use_total += in_use.sum(dim=1).float().mean()
                in_use_checks += 1
    bot_minutes = world_count * life_steps / per_minute
    found = first_view >= 0
    view_seconds = first_view.float() * time_step
    life_count = known.sum(dim=1) # (worlds,), different stars collected in the life
    late_count = (late_stars > 0).sum(dim=1) # (worlds,), different stars collected in the second half
    known_share = known_steps.double() / known_steps.sum()
    gap_share = gap_total / gap_total.sum().clamp(min=1)
    rows: dict[str, str] = {}
    rows['stars per minute'] = f'{quarter_stars.sum().item() / bot_minutes:.2f}'
    for q, name in enumerate(['first', 'second', 'third', 'fourth']):
        rows[f'  in the {name} quarter of the life'] = f'{4 * quarter_stars[q].item() / bot_minutes:.2f}'
    for limit in view_limits:
        rows[f'a star in view within {limit} s'] = f'{(found & (view_seconds < limit)).float().mean().item():.2f}'
    rows['a star in view within the life'] = f'{found.float().mean().item():.2f}'
    rows['mean speed'] = f'{speed_total.item() / life_steps:.0f}'
    rows['share of time with the boundary in view'] = f'{boundary_total.item() / life_steps:.2f}'
    rows['different stars collected in the life, mean'] = f'{life_count.float().mean().item():.2f}'
    for k in range(top + 1):
        share = (life_count >= k if k == top else life_count == k).float().mean().item()
        rows[f'  share of bots with {k}{" or more" if k == top else ""}'] = f'{share:.2f}'
    rows['different stars collected in the second half, mean'] = f'{late_count.float().mean().item():.2f}'
    rows[f'stars in use in the second half (collected in the last {1.5 * charge_time:.0f} s)'] = \
        f'{in_use_total.item() / max(in_use_checks, 1):.2f}'
    for k in range(1, top + 1):
        enough = known_share[k].item() >= 0.005 # too little time to give a rate
        rate = known_stars[k].item() / max(known_steps[k].item(), 1) * per_minute
        rows[f'stars per minute while knowing {k} star{"" if k == 1 else "s"}'] = f'{rate:.1f}' if enough else '-'
    for k in range(1, top + 1):
        rows[f'share of time knowing {k} star{"" if k == 1 else "s"}'] = f'{known_share[k].item():.2f}'
    for name, share in zip(gap_names, gap_share.tolist()):
        rows[f'repeat collections {name} charge times after the last'] = f'{share:.2f}'
    return rows

path = os.path.join(checkpoint_dir, 'checkpoint.pt' if epoch is None else f'checkpoint.{epoch}.pt')
print(f'checkpoint = {path}', flush=True)
checkpoint = torch.load(path, weights_only=True, map_location=torch.empty(0).device) # onto the default device
start = time.perf_counter()
columns: list[dict[str, str]] = []
for name, noise, hidden in runs:
    print(f'playing: {name}', flush=True)
    columns.append(play(checkpoint['target_model'], noise))
seconds = time.perf_counter() - start

label_width = max(len(label) for label in columns[0]) + 2
widths = [max(len(name), 6) + 2 for name, _, _ in runs]
source = 'checkpoints' if backup is None else backup
lines = [f'{source} | epoch {checkpoint["epoch"]} | {world_count} worlds, lives of {life_steps * time_step:.0f} s,'
         f' charge time {charge_time} s | {time.strftime("%Y-%m-%d %H:%M")} | played in {seconds:.0f} s',
         ' ' * label_width + ''.join(name.rjust(width) for (name, _, _), width in zip(runs, widths))]
for label in columns[0]:
    values = ''.join(column[label].rjust(width) for column, width in zip(columns, widths))
    lines.append(label.ljust(label_width) + values)
text = '\n'.join(lines)
print(text)
with open(log_path, 'a') as file:
    file.write(text + '\n\n')
