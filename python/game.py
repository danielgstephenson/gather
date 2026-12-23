import os
os.environ.setdefault('GATHER_DEVICE', 'cpu')
from orb import Agent
from checkpoint import load_checkpoint
import json, queue, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import torch
from config import *
from simulation import Blade, Simulation, step
from reset import reset

def log(*args):
    print(*args, file=sys.stderr)

# game.log holds the history of the most recent game, one JSON object on each line. It is replaced at startup.
#   init: the world, the orbs and the settings, once
#   state: for every step at which the bots begin to think, the world as they saw it and what they made of it.
#          It is written think_delay steps later, when their choices take effect, under the step they began at
#   event: a death, a star collected, a kill, a player taking over an agent or leaving it, on the step it happens,
#          and the game pausing for want of a player or resuming, with the step it stopped before
game_log = open(os.path.join(os.path.dirname(__file__), 'game.log'), 'w', buffering=1) # flushed at every line

def record(entry: dict):
    game_log.write(json.dumps(entry, separators=(',', ':')) + "\n")

def rounded(values: torch.Tensor, digits: int = 1) -> list: # a tensor as nested lists of rounded numbers
    return [rounded(row, digits) for row in values] if values.dim() > 1 else [round(x, digits) for x in values.tolist()]

def send(message: dict):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()

inbox: queue.Queue = queue.Queue()
unattended_time = 600 # seconds of game played whether or not a player is connected. After that, the game waits for one

# A step on which the bots think takes longer than a tick, so a message sent the moment its step is done would
# arrive unevenly. Each message is held instead until a fixed delay after its tick, and a thread sends it then.
send_delay = 0.04 # seconds from a step's tick to its messages being sent, longer than any one step takes
outbox: queue.Queue = queue.Queue() # (when to send, message), in the order they are to be sent

def write_stdout():
    while True:
        when, message = outbox.get()
        time.sleep(max(0.0, when - time.perf_counter()))
        send(message)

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
sim.worker = ThreadPoolExecutor(max_workers=1) # the bots think here while the physics goes on
reset(sim, torch.ones(1, dtype=torch.bool))
sim.harvester_model.eval()
sim.attacker_model.eval()
# sim.action_noise = 0.0
# sim.hold_time = 0.1
model_epoch: dict[str, int | None] = {} # the epoch each kind's model was trained to, or None if it is untrained
for kind, model in (('harvester', sim.harvester_model), ('attacker', sim.attacker_model)):
    checkpoint = load_checkpoint(kind, sim.device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model'])
    model_epoch[kind] = None if checkpoint is None else checkpoint['epoch']

def main():
    torch.set_num_threads(1)
    agent_count = len(sim.agents)
    slot_of = {agent.orb_index: slot for slot, agent in enumerate(sim.agents)}
    player_actions = torch.zeros(agent_count, dtype=torch.long)
    piloted = torch.zeros(agent_count, dtype=torch.bool)
    threading.Thread(target=read_stdin, daemon=True).start()
    threading.Thread(target=write_stdout, daemon=True).start()
    world_radius = round(sim.world_radius[0].item(), 2)
    send({ "type": "init", "world_radius": world_radius, "orbs": describe(sim) })
    record({
        "type": "init", "world_radius": world_radius, "orbs": describe(sim), # an orb's index is its place in this list
        "agents": sim.agent_ids.tolist(), "blades": sim.blade_ids.tolist(), # the orb of each agent and of its blade
        "stars": sim.star_ids.tolist(), "star_positions": rounded(sim.position[0, sim.star_ids]),
        "epoch": model_epoch, # of each kind's model, or null if it is untrained
        "time_step": time_step, "choice_stride": choice_stride, "view_radius": view_radius,
        "action_noise": sim.action_noise, "hold_time": sim.hold_time,
        "actions": rounded(action_tensor, 3), # the thrust of each action, the first being a stop
    })
    next_tick = time.perf_counter()
    star_set = set(sim.star_ids.tolist())
    mover_ids = torch.tensor([i for i in range(len(sim.orbs)) if i not in star_set], dtype=torch.long)
    sent_stars = None
    state: dict = {} # the world at the step the bots last began to think, until what they made of it is known
    paused = False # whether the game is waiting for a player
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
                    for name, changed in (('join', joined), ('leave', was_piloted & ~piloted)):
                        for agent in changed.nonzero().flatten().tolist():
                            record({"type": "event", "step": sim.step_count, "event": name, "agent": agent})
        waiting = sim.step_count * time_step >= unattended_time and not bool(piloted.any()) # no player is connected
        if waiting != paused:
            paused = waiting
            record({"type": "event", "step": sim.step_count, "event": "pause" if paused else "resume"})
            log(f"{'paused, waiting for a player' if paused else 'resumed'} at step {sim.step_count}")
        if paused: # nothing is played and nothing is sent
            time.sleep(time_step)
            next_tick = time.perf_counter() # so the game resumes at its own pace, with no steps to catch up
            continue
        sim.pilot[0,:] = torch.where(piloted, player_actions, -1)
        send_time = next_tick + send_delay # when this step's messages go out
        step_count = sim.step_count # the step about to be taken
        thinking = step_count % choice_stride == 0 # the bots begin to think on this step
        before_position = sim.position[0, sim.agent_ids].clone() # (agents, 2), where a death at this step happens
        before_charge = sim.charge[0].clone() # (stars,)
        if thinking: # the world as the bots are about to see it
            state = {
                "type": "state", "step": step_count,
                "positions": rounded(sim.position[0, mover_ids]), # of every orb but the stars, in the order of init
                "velocities": rounded(sim.velocity[0, sim.agent_ids]), # of the agents
                "blade_velocities": rounded(sim.velocity[0, sim.blade_ids]),
                "charges": rounded(sim.charge[0], 3), "scores": rounded(sim.score[0], 2),
                "piloted": piloted.nonzero().flatten().tolist(), # the agents a player is steering
                "grace": (sim.grace[0] > 0).nonzero().flatten().tolist(), # the agents in their grace period
            }
        step(sim)
        if step_count % choice_stride == think_delay: # what the bots made of it has just taken effect
            state["gradients"] = rounded(sim.gradient[0], 6) # (agents, 2), of each bot, piloted or not
            in_force = torch.where(sim.pilot[0] >= 0, sim.pilot[0], sim.action[0]) # (agents,), a player's or the bot's
            state["actions"] = in_force.tolist()
            record(state)
        last = (sim.cursor - 1) % sim.block_size # where the step just taken was recorded
        cause, gained = sim.deaths[0, :, last], sim.rewards[0, :, last] > 0 # (agents, 2) and (agents,)
        for agent in cause.any(dim=-1).nonzero().flatten().tolist():
            by = [name for name, hit in zip(('harvester', 'attacker'), cause[agent].tolist()) if hit]
            record({"type": "event", "step": step_count, "event": "death", "agent": agent, "by": by,
                    "position": rounded(before_position[agent])})
        for agent in gained.nonzero().flatten().tolist(): # a star for a harvester and a kill for an attacker
            name = "star" if bool(sim.is_harvester[agent]) else "kill"
            record({"type": "event", "step": step_count, "event": name, "agent": agent})
        for star in ((before_charge >= 1) & (sim.charge[0] < 1)).nonzero().flatten().tolist():
            record({"type": "event", "step": step_count, "event": "drained", "star": star})
        stars = [[round(x, 2), round(y, 2)] for x, y in sim.position[0, sim.star_ids].tolist()]
        if stars != sent_stars:
            outbox.put((send_time, { "type": "stars", "positions": stars }))
            sent_stars = stars
        positions = [[round(x, 2), round(y, 2)] for x, y in sim.position[0, mover_ids].tolist()]
        charges = [round(x, 3) for x in sim.charge[0].tolist()]
        scores = [round(x, 2) for x in sim.score[0].tolist()]
        outbox.put((send_time, { "type": "state", "positions": positions, "charges": charges, "scores": scores}))
        now = time.perf_counter()
        next_tick = max(next_tick + time_step, now - 0.25)
        time.sleep(max(0.0, next_tick - now))

if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
