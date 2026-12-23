# Takes the preference head out of the checkpoints made while the bots had one, so that training can go on from them.
# The rest of each model, its optimiser, its epoch and its horizon are kept. Run it once, with no arguments.

import os
import shutil
import torch
from bot import Bot
from checkpoint import checkpoint_dir, get_checkpoint_path

prefix = 'preference_head.'
parameter_count = len(list(Bot().parameters())) # the tensors the optimiser steps, now that the head is gone

for kind in ('harvester', 'attacker'):
    path = get_checkpoint_path(kind)
    checkpoint = torch.load(path, weights_only=True, map_location='cpu')
    names = list(checkpoint['model'])
    head = [name for name in names if name.startswith(prefix)]
    if not head:
        print(f'{kind}: no preference head, left alone')
        continue
    assert names[-len(head):] == head # the head's tensors come last, so the optimiser's come last as well
    shutil.copy(path, os.path.join(checkpoint_dir, f'{kind}.with_preference.pt'))
    for model in ('model', 'target_model'):
        checkpoint[model] = {name: value for name, value in checkpoint[model].items() if not name.startswith(prefix)}
    opt = checkpoint['opt']
    opt['state'] = {index: state for index, state in opt['state'].items() if index < parameter_count}
    for group in opt['param_groups']:
        group['params'] = [index for index in group['params'] if index < parameter_count]
    torch.save(checkpoint, path)
    print(f"{kind}: {len(head)} tensors of the preference head removed at epoch {checkpoint['epoch']}")
