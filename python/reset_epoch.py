import os
import shutil
import torch
from checkpoint import checkpoint_dir, get_checkpoint_path

kind = 'attacker'
new_epoch = 350

path = get_checkpoint_path(kind)
shutil.copy(path, os.path.join(checkpoint_dir, f'{kind}.before_reset.pt'))
checkpoint = torch.load(path, weights_only=True, map_location='cpu')
print(f"{kind}: epoch {checkpoint['epoch']} becomes epoch {new_epoch}, horizon stays at {checkpoint['horizon']:.0f}")
checkpoint['epoch'] = new_epoch
torch.save(checkpoint, path)
