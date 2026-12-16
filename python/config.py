from math import cos, sin, pi
import sys
import torch
import os
import json
from pathlib import Path

default_device = 'cuda' if torch.cuda.is_available() else 'cpu'
device = torch.device(os.environ.get('GATHER_DEVICE', default_device))

print("device = " + str(device), file=sys.stderr)
physics_dtype = torch.float32
torch.set_default_device(device)
torch.set_printoptions(sci_mode=False, precision=4)

params = json.loads((Path(__file__).parent.parent / 'shared' / 'params.json').read_text())

time_step: float = params['time_step']
agent_radius: float = params['agent_radius']
blade_radius: float = params['blade_radius']
star_radius: float = params['star_radius']
rock_count: int = params['rock_count']
agent_count: int = params['agent_count']
star_count: int = params['star_count']
view_radius: float = params['view_radius']

world_radius_min = 500
world_radius_max = 600
star_separation_min = 200
star_separation_max = 350

agent_drag = 1.0
blade_drag = 0.01
rock_drag = 0.5
spring_power = 3
move_power = 70
max_speed = 200
charge_time = 15
star_value = 10
score_decay = 0.01

observer_token_size = 7 # velocity 2, score 1, blade position 2, blade velocity 2
star_token_size = 4 # offset 2, charge 1, seen 1
boundary_token_size = 3 # offset 2, seen 1
star_view_count = 4

hold_time = 0.5 # the mean time an action stays in force (in seconds)
action_noise = 0.2
choice_stride = 10 # simulation steps between the steps at which a bot thinks and may get to choose

world_count = 16000 # the number of worlds per simulation
block_size = 500 # the number of simulation steps per block
block_count = 12 # the number of blocks before a world is reset
epoch_size = 1 # the number of blocks per epoch, after which the log and the checkpoint are written
burn_in = 10 # the number of epochs before the first update of the target model
target_interval = 1 # the number of epochs between target model updates, after the burn-in 
horizon_interval = 10 # the number of epochs between horizon updates, after the burn-in

horizon_start = 1.0 # the expected horizon when training begins (in seconds)
horizon_max = 32.0 # the expected horizon the curriculum ends at (in seconds)
horizon_step = 1.0 # the rate by which the expected horizon increases

batch_size = 4000 # the number of samples per batch

summary_width = 8 # number of memories pooled into one summary
memory_stride1 = 100 # simulation steps between level 1 memories
memory_stride2 = memory_stride1 * summary_width # simulation steps between level 2 memories
memory_size = 16 # memories each agent can hold at each level

assert memory_size >= summary_width + block_size // memory_stride1 # training reads a block's bags after it is played
assert memory_stride1 % choice_stride == 0 # the bot must think on every step at which a memory is written
assert block_size % choice_stride == 0 # and on the first step of every block

action_vector_list = [[0.0,0.0]]
for i in range(8):
    angle = 2 * pi * i / 8
    vision_dir = [cos(angle), sin(angle)]
    action_vector_list.append(vision_dir)
action_tensor = torch.tensor(action_vector_list,dtype=physics_dtype)
actions = torch.tensor([i for i in range(9)])
action_count = actions.shape[0]