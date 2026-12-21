# test_device.py looks for why the harvesters act differently on the gpu in a small simulation.
# It plays the harvester checkpoint against untrained attackers, with the game's noise and hold time, in several
# variants, and then compares the advantages the model gives for the same observations computed in different ways.
# Usage: python test_device.py
import os, subprocess, sys
from typing import Any

play_time = 30 # seconds of play in each variant
variants = [ # device, worlds, mode, full precision
    ('cpu', 4, 'eval', False),
    ('cuda', 4, 'eval', False),
    ('cuda', 4, 'train', False),
    ('cuda', 4, 'eval', True),
    ('cuda', 32, 'eval', False),
]

def cut(item, world_count: int, row_count: int, keep: int) -> Any: # the first worlds of a tensor or of a tuple of them
    import torch
    if isinstance(item, torch.Tensor):
        if item.shape[0] == world_count:
            return item[:keep]
        assert item.shape[0] == row_count, item.shape
        return item[:keep * (row_count // world_count)]
    parts = [cut(part, world_count, row_count, keep) for part in item]
    return type(item)(*parts) if hasattr(item, '_fields') else tuple(parts) # a named tuple or a plain one

def to_cpu(item) -> Any:
    import torch
    if isinstance(item, torch.Tensor):
        return item.cpu()
    parts = [to_cpu(part) for part in item]
    return type(item)(*parts) if hasattr(item, '_fields') else tuple(parts)

def play(world_count: int, mode: str, precise: bool):
    import torch
    from config import time_step, choice_stride
    from simulation import Simulation, step
    from reset import reset
    from checkpoint import load_checkpoint
    from observe import select
    from memory import get_bags
    if precise:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
    torch.manual_seed(0)
    sim = Simulation(world_count=world_count)
    reset(sim, torch.ones(world_count, dtype=torch.bool)) # as game.py does
    checkpoint = load_checkpoint('harvester', sim.device)
    assert checkpoint is not None, 'there is no harvester checkpoint'
    model = sim.harvester_model
    model.load_state_dict(checkpoint['model'])
    for item in (model, sim.attacker_model):
        item.train(mode == 'train')
    sim.action_noise = 0.2
    sim.hold_time = 0.5
    harvester_count = int(sim.is_harvester.sum())
    stop_total, stop_edge, thought, collected, full = 0.0, 0.0, 0, 0.0, 0.0
    step_count = round(play_time / time_step)
    with torch.no_grad():
        for index in range(step_count):
            before = sim.charge >= 1 # (worlds, stars)
            thinking = sim.step_count % choice_stride == 0
            step(sim)
            collected += (before & (sim.charge < 1)).sum().item()
            if thinking:
                advantage = sim.advantage[:, sim.is_harvester] # (worlds, harvesters, actions), the first being a stop
                stop_total += (advantage.argmax(dim=-1) == 0).float().mean().item()
                stop_edge += (advantage[:, :, 0] - advantage[:, :, 1:].mean(dim=-1)).mean().item()
                thought += 1
            if index >= step_count // 2:
                full += (sim.charge >= 1).float().mean().item()
    minutes = play_time / 60
    precision = 'full precision' if precise else 'as it comes'
    print(f'{str(sim.device):>5}, {world_count:>2} worlds, {mode:>5}, {precision:>14} | '
          f'prefers stop: {stop_total / thought:.2f}, stop edge: {stop_edge / thought:+.5f}, '
          f'stars: {collected / world_count / harvester_count / minutes:.2f}, '
          f'full: {full / (step_count - step_count // 2):.2f}', flush=True)
    if world_count < 32:
        return
    # the same observations, three ways: every world at once, the first world alone, and on the cpu
    print(f'  torch {torch.__version__}, matmul tf32: {torch.backends.cuda.matmul.allow_tf32}, '
          f'cudnn tf32: {torch.backends.cudnn.allow_tf32}, '
          f'precision: {torch.get_float32_matmul_precision()}', flush=True)
    archive, bags = select(sim.observation, sim.is_harvester), get_bags(sim, sim.is_harvester)
    rows = world_count * harvester_count
    whole = model.think(archive, *bags)[3] # (worlds, harvesters, actions)
    again = model.think(archive, *bags)[3]
    alone = model.think(cut(archive, world_count, rows, 1), *cut(bags, world_count, rows, 1))[3]
    four = model.think(cut(archive, world_count, rows, 4), *cut(bags, world_count, rows, 4))[3]
    def report(name: str, other, keep: int):
        gap = (other.cpu() - whole[:keep].cpu())
        edge = (other[:, :, 0] - other[:, :, 1:].mean(dim=-1)).mean().item()
        print(f'  {name}: largest difference from every world at once {gap.abs().max().item():.7f}, '
              f'stop edge {edge:+.5f}', flush=True)
    edge = (whole[:, :, 0] - whole[:, :, 1:].mean(dim=-1))
    print(f'  every world at once: stop edge {edge.mean().item():+.5f}, in the first four worlds '
          f'{edge[:4].mean().item():+.5f}, typical size of an advantage {whole.abs().mean().item():.5f}', flush=True)
    report('the same again', again, world_count)
    report('first world alone', alone, 1)
    report('first four worlds', four, 4)
    if sim.device.type == 'cuda':
        try:
            torch.set_default_device('cpu')
            model.cpu()
            small = to_cpu(cut(archive, world_count, rows, 4)), to_cpu(cut(bags, world_count, rows, 4))
            on_cpu = model.think(small[0], *small[1])[3]
            report('first four worlds, on the cpu', on_cpu, 4)
        except Exception as error:
            print(f'  the cpu comparison failed: {error}', flush=True)

if __name__ == '__main__':
    if len(sys.argv) > 1: # a child, playing one variant on the device in GATHER_DEVICE
        play(int(sys.argv[1]), sys.argv[2], sys.argv[3] == 'True')
    else:
        folder = os.path.dirname(os.path.abspath(__file__))
        for device, world_count, mode, precise in variants:
            device = os.environ.get('TEST_DEVICE', device) # for trying the script where there is no gpu
            environment = {**os.environ, 'GATHER_DEVICE': device}
            command = [sys.executable, os.path.abspath(__file__), str(world_count), mode, str(precise)]
            result = subprocess.run(command, env=environment, cwd=folder, capture_output=True, text=True)
            lines = [line for line in result.stdout.splitlines() if line.strip()]
            print('\n'.join(lines))
            if result.returncode != 0:
                print(f'{device}, {world_count} worlds | failed: {result.stderr.strip()[-600:]}')
