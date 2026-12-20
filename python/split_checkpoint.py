# Splits an old checkpoint, which held both kinds, into one file for each kind. The old file is left as it is.
#   python split_checkpoint.py        splits checkpoint.pt into harvester.pt and attacker.pt
#   python split_checkpoint.py 50     splits checkpoint.50.pt into harvester.50.pt and attacker.50.pt
# A file that already exists is left alone. To play or train from a numbered file, copy it over harvester.pt
# or attacker.pt.

import os
import sys
import torch
from checkpoint import checkpoint_dir

suffix = f'.{int(sys.argv[1])}.pt' if len(sys.argv) > 1 else '.pt' # the same ending for the old file and the new ones
old_path = os.path.join(checkpoint_dir, 'checkpoint' + suffix)
old = torch.load(old_path, weights_only=True, map_location='cpu')
for kind in ('harvester', 'attacker'):
    path = os.path.join(checkpoint_dir, kind + suffix)
    if os.path.exists(path):
        print(f'{path} already exists, so it was left alone')
        continue
    torch.save({**old[kind], 'epoch': old['epoch'], 'horizon': old['horizon']}, path)
    print(f"wrote {path} at epoch {old['epoch']}, horizon {old['horizon']:.0f}")
