# Where checkpoints are kept, and how one is saved and loaded.
# Each kind of agent has its own checkpoint, harvester.pt or attacker.pt, holding its model, its target model,
# its optimiser, and the epoch and horizon its training has reached.

import os
import shutil
from typing import Any
import torch

checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
os.makedirs(checkpoint_dir, exist_ok=True)

def get_checkpoint_path(kind: str) -> str: # kind is 'harvester' or 'attacker'
    return os.path.join(checkpoint_dir, f'{kind}.pt')

def load_checkpoint(kind: str, device: torch.device) -> dict[str, Any] | None:
    path = get_checkpoint_path(kind)
    if not os.path.exists(path):
        return None
    return torch.load(path, weights_only=True, map_location=device)

def save_checkpoint(kind: str, checkpoint: dict[str, Any]):
    path = get_checkpoint_path(kind)
    temp_path = path + '.tmp'
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, path) # the old checkpoint stays whole until the new one is complete
    epoch = checkpoint['epoch']
    if epoch % 10 == 0:
        shutil.copy(path, os.path.join(checkpoint_dir, f'{kind}.{epoch}.pt')) # keep every tenth epoch
