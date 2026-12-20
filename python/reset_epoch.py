# Sets a kind's checkpoint back to epoch 0, keeping its weights, its optimiser and its horizon.
#   python reset_epoch.py attacker
# Training then runs its schedule from the start: the full learning rate until the epoch at which the horizon
# would have topped out, and the decay after that. The checkpoint as it was is kept as <kind>.before_reset.pt.

import os
import shutil
import sys
import torch
from checkpoint import checkpoint_dir, get_checkpoint_path

kind = 'attacker'
path = get_checkpoint_path(kind)
shutil.copy(path, os.path.join(checkpoint_dir, f'{kind}.before_reset.pt'))
checkpoint = torch.load(path, weights_only=True, map_location='cpu')
print(f"{kind}: epoch {checkpoint['epoch']} becomes epoch 0, horizon stays at {checkpoint['horizon']:.0f}")
checkpoint['epoch'] = 0
torch.save(checkpoint, path)
