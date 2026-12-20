# Where checkpoints are kept, and how one is saved and loaded.
# A checkpoint holds the epoch, the horizon, and what trains each kind of agent under 'harvester' and 'attacker':
# its model, its target model and its optimiser.

import os
import shutil
from typing import Any
import torch

checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
checkpoint_stem = os.path.join(checkpoint_dir, 'checkpoint')
checkpoint_path = checkpoint_stem + '.pt'
os.makedirs(checkpoint_dir, exist_ok=True)

def load_checkpoint(device: torch.device) -> dict[str, Any] | None:
    if not os.path.exists(checkpoint_path):
        return None
    return torch.load(checkpoint_path, weights_only=True, map_location=device)

def save_checkpoint(checkpoint: dict[str, Any]):
    temp_path = checkpoint_path + '.tmp'
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, checkpoint_path) # the old checkpoint stays whole until the new one is complete
    epoch = checkpoint['epoch']
    if epoch % 10 == 0:
        shutil.copy(checkpoint_path, f'{checkpoint_stem}.{epoch}.pt') # keep every tenth epoch
