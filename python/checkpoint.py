# Where checkpoints are kept, and how one is saved and loaded.

import os
import shutil
from typing import Any
import torch
from bot import Bot

checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
checkpoint_stem = os.path.join(checkpoint_dir, 'checkpoint')
checkpoint_path = checkpoint_stem + '.pt'
os.makedirs(checkpoint_dir, exist_ok=True)

def load_checkpoint(model: Bot, device: torch.device) -> dict[str, Any] | None:
    if not os.path.exists(checkpoint_path):
        return None
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=device)
    model.load_state_dict(checkpoint['model'])
    return checkpoint

def save_checkpoint(model: Bot, target_model: Bot, opt: torch.optim.Optimizer, epoch: int, horizon: float):
    checkpoint: dict[str, Any] = {
        'model': model.state_dict(),
        'target_model': target_model.state_dict(),
        'opt': opt.state_dict(),
        'epoch': epoch,
        'horizon': horizon,
    }
    temp_path = checkpoint_path + '.tmp'
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, checkpoint_path) # the old checkpoint stays whole until the new one is complete
    if epoch % 10 == 0:
        shutil.copy(checkpoint_path, f'{checkpoint_stem}.{epoch}.pt') # keep every tenth epoch
