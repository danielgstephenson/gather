import os
os.environ.setdefault('GATHER_DEVICE', 'cpu')
from orb import Agent
from checkpoint import load_checkpoint
import json, queue, sys, threading, time
import torch
from config import *
from simulation import Blade, Simulation, step
from reset import reset

def log(*args):
    print(*args, file=sys.stderr)

def send(message: dict):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()

inbox: queue.Queue = queue.Queue()

def read_stdin():
    for line in sys.stdin:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            log("bad message:", line)
            continue
        if isinstance(message, dict):
            inbox.put(message)
        else:
            log("bad message:", line)
    inbox.put({"type": "quit"}) # stdin closed, so Node has gone away

def describe(sim: Simulation) -> list[dict]:
    orbs = []
    for orb in sim.orbs:
        entry = {
            "role": orb.role,
            "radius": round(sim.radius[0, orb.orb_index].item(), 2),
        }
        if isinstance(orb, Agent):
            entry["goal"] = orb.goal
        if isinstance(orb, Blade):
            entry["owner"] = orb.agent.orb_index
            entry["goal"] = orb.agent.goal
        orbs.append(entry)
    return orbs

def parse_actions(values, slot_of: dict[int, int]) -> dict[int, int] | None:
    if not isinstance(values, dict):
        return None
    parsed = {}
    for key, action in values.items():
        if not key.isdigit() or int(key) not in slot_of:
            return None
        if type(action) is not int or not 0 <= action < len(action_tensor):
            return None
        parsed[slot_of[int(key)]] = action
    return parsed

sim = Simulation(world_count=1)
reset(sim, torch.ones(1, dtype=torch.bool))
sim.harvester_model.eval()
sim.attacker_model.eval()
sim.action_noise = 0.2
sim.hold_time = 0.5
checkpoint = load_checkpoint(sim.device)
if checkpoint is not None:
    sim.harvester_model.load_state_dict(checkpoint['harvester']['model'])
    sim.attacker_model.load_state_dict(checkpoint['attacker']['model'])

def main():
    torch.set_num_threads(1)
    agent_count = len(sim.agents)
    slot_of = {agent.orb_index: slot for slot, agent in enumerate(sim.agents)}
    player_actions = torch.zeros(agent_count, dtype=torch.long)
    piloted = torch.zeros(agent_count, dtype=torch.bool)
    threading.Thread(target=read_stdin, daemon=True).start()
    world_radius = round(sim.world_radius[0].item(), 2)
    send({ "type": "init", "world_radius": world_radius, "orbs": describe(sim) })
    next_tick = time.perf_counter()
    star_set = set(sim.star_ids.tolist())
    mover_ids = torch.tensor([i for i in range(len(sim.orbs)) if i not in star_set], dtype=torch.long)
    sent_stars = None
    while True:
        while not inbox.empty():
            message = inbox.get()
            kind = message.get("type")
            if kind == "quit":
                return
            if kind == "actions":
                parsed = parse_actions(message.get("actions"), slot_of)
                if parsed is not None:
                    was_piloted = piloted.clone()
                    piloted.zero_()
                    for slot, action in parsed.items():
                        piloted[slot] = True
                        player_actions[slot] = action
                    joined = piloted & ~was_piloted # (agents,), the agents a player has just taken over
                    sim.score[0, joined] = 0
        sim.pilot[0,:] = torch.where(piloted, player_actions, -1)
        step(sim)
        stars = [[round(x, 2), round(y, 2)] for x, y in sim.position[0, sim.star_ids].tolist()]
        if stars != sent_stars:
            send({ "type": "stars", "positions": stars })
            sent_stars = stars
        positions = [[round(x, 2), round(y, 2)] for x, y in sim.position[0, mover_ids].tolist()]
        charges = [round(x, 3) for x in sim.charge[0].tolist()]
        scores = [round(x, 2) for x in sim.score[0].tolist()]
        send({ "type": "state", "positions": positions, "charges": charges, "scores": scores})
        now = time.perf_counter()
        next_tick = max(next_tick + time_step, now - 0.25)
        time.sleep(max(0.0, next_tick - now))

if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
