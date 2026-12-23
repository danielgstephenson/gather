from math import cos, sin, pi
import sys
import torch
import os
import json
from pathlib import Path

_default_device = 'cuda' if torch.cuda.is_available() else 'cpu'
device = torch.device(os.environ.get('GATHER_DEVICE', _default_device))

print("device = " + str(device), file=sys.stderr)
physics_dtype = torch.float32
torch.set_default_device(device)
torch.set_printoptions(sci_mode=False, precision=4)

_params = json.loads((Path(__file__).parent.parent / 'shared' / 'params.json').read_text())

time_step: float = _params['time_step']

harvester_count: int = _params['harvester_count']
attacker_count: int = _params['attacker_count']
agent_count = harvester_count + attacker_count
star_count: int = _params['star_count']
rock_count: int = _params['rock_count']
star_radius: float = _params['star_radius']
view_radius: float = _params['view_radius']

harvester_radius = 15
harvester_blade_radius = 10
attacker_radius = 30
attacker_blade_radius = 20
min_rock_radius = 30
max_rock_radius = 150

world_radius_min = 2000
world_radius_max = 2100
star_separation_min = 100
star_separation_max = 350

agent_drag = 1.0
blade_drag = 0.01
rock_drag = 0.5
spring_power = 3
move_power = 70
max_speed = 200
rock_speed_target = 30
charge_time = 120
star_value = 100
kill_value = 100
score_decay = 0.002

attacker_death_cost = 0 # the share of its score an attacker loses when it dies. A harvester loses all of it
distance_penalty = 2 # points per second off the reward of an attacker with no harvester in view, and less with one nearer
grace_time = 1.0 # seconds after a respawn or a reset in which an agent can neither kill nor be killed
grace_steps = round(grace_time / time_step)
spawn_clearance = 400 # an agent respawns at least this far from every living agent, where such a place is found
spawn_tries = 256 # the number of random places a world considers each time it chooses where its agents would respawn

score_scale = 0.05 / star_value
reward_scale = 1 / star_value

# every token holds its scalars first, then its vectors as pairs, then the seen flag if it has one
observer_token_size = 7 # score 1, velocity 2, blade position 2, blade velocity 2
observer_scalar_count = 1 # how many of a token's leading numbers are scalars
star_token_size = 4 # charge 1, offset 2, seen 1
star_scalar_count = 1
rock_token_size = 6 # radius 1, offset 2, velocity 2, seen 1
rock_scalar_count = 1
boundary_token_size = 3 # offset 2, seen 1
boundary_scalar_count = 0
other_agent_token_size = 9 # offset 2, velocity 2, blade offset 2, blade velocity 2, seen 1: a harvester or an attacker
other_agent_scalar_count = 0

star_view_count = 8
rock_view_count = 8
harvester_view_count = 5 # how many other harvesters an agent can attend to
attacker_view_count = 5 # how many other attackers

hold_time = 0.25 # the mean time an action stays in force (in seconds)
action_noise = 0.1
choice_stride = 10 # simulation steps between the steps at which a bot thinks and may get to choose
think_delay = 3 # steps from the bots beginning to think to their choices taking effect, the time thinking is allowed

world_count = 150 # the number of worlds per simulation
batch_size = 1000 # the number of samples per batch

block_size = 500 # the number of simulation steps per block
block_count = 48 # the number of blocks before a world is reset
epoch_size = 1 # the number of blocks per epoch, after which the log and the checkpoint are written
burn_in = 10 # the number of epochs before the first update of the target model
target_interval = 5 # the number of epochs between target model updates, after the burn-in 
horizon_interval = 10 # the number of epochs between horizon updates, after the burn-in

horizon_start = 1.0 # the expected horizon when training begins (in seconds)
horizon_max = 32.0 # the expected horizon the curriculum ends at (in seconds)
horizon_step = 1.0 # the rate by which the expected horizon increases

window_width = 16 # number of memories pooled into one summary
ring_stride1 = 50 # simulation steps between level 1 memories
ring_stride2 = ring_stride1 * window_width # simulation steps between level 2 memories
memory_size = 32 # memories each agent can hold at each level

assert memory_size >= window_width + block_size // ring_stride1 # training reads a block's bags after it is played
assert ring_stride1 % choice_stride == 0 # the bot must think on every step at which a memory is written
assert block_size % choice_stride == 0 # and on the first step of every block
assert 0 <= think_delay < choice_stride # a choice takes effect before the bots think again
assert spawn_tries >= agent_count # every agent of a world is kept a different place to respawn

_angles = [2 * pi * k / 8 for k in range(8)] # a leading underscore keeps a name out of a star import
action_tensor = torch.tensor([[0.0, 0.0]] + [[cos(a), sin(a)] for a in _angles], dtype=physics_dtype) # (actions, 2)
action_count = action_tensor.shape[0]
