import torch
import reset
from config import block_size, block_count, device
from simulation import Simulation, step

path = 'checkpoints/backup 2026-12-15-E/checkpoint.pt' # the checkpoint to replay
worlds = 4000
blocks = 26 # the first half lets the mix of ages settle, the second half is measured

checkpoint = torch.load(path, weights_only=True, map_location=device)
print(f'{path}, epoch {checkpoint["epoch"]}, horizon {checkpoint["horizon"]:.0f}')
for share in (0.5, 0.0): # the old spawning, then the new
    torch.manual_seed(0)
    reset.near_star_share = share
    sim = Simulation(worlds, block_size)
    sim.model.load_state_dict(checkpoint['target_model'])
    reset.reset(sim, torch.ones(worlds, dtype=torch.bool))
    world_age = torch.randint(0, block_count, (worlds,)) # blocks since each world was reset (staggered)
    full_shares, nets = [], []
    for block in range(blocks):
        for _ in range(block_size): step(sim)
        world_age += 1
        done = world_age >= block_count
        full_shares.append((sim.charge >= 1).float().mean().item()) # measured as train.py measures it
        nets.append(sim.rewards.mean().item())
        reset.reset(sim, done)
        world_age[done] = 0
    late = blocks // 2
    full_share = sum(full_shares[late:]) / (blocks - late)
    net = sum(nets[late:]) / (blocks - late)
    print(f'near_star_share {share}: full_share {full_share:.4f}, net {net:.4f}')
print(f'noise {sim.action_noise}, hold {sim.hold_time}, {worlds} worlds, blocks {blocks // 2 + 1} to {blocks}')
