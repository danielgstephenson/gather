import os
os.environ.setdefault('GATHER_DEVICE', 'cpu')
from orb import Agent
from checkpoint import load_checkpoint
import copy, json, queue, shutil, sys, threading, time
from concurrent.futures import Future, ThreadPoolExecutor
import torch
from torch import Tensor
from torch.fx.experimental.proxy_tensor import make_fx
from typing import Callable
from bot import Bot
from equivariance import Bundle
from memory import Bag
from observe import Archive
from config import *
from simulation import Blade, Insight, Simulation, advance, gather, step
from reset import reset

def log(*args):
    print(*args, file=sys.stderr)

# Settings that one machine may want different from another. The values here are the ones kept in git.
# A machine that wants others gives them in a file named local.py beside this one, which git does not track.
# Each line of it sets one of these names, for example: write_log = True
write_log = False # whether game.log is written. When it is off, the file is left as it was
write_timing = False # whether a line of timings is printed every timing_interval seconds of game
think_apart = True # whether the bots think in a thread of their own while the physics goes on, or within the step
compile_physics = True # whether the physics is compiled as the game starts, which makes every step much cheaper
compile_thinking = True # whether the bots' thinking is compiled as well, which makes every thought much cheaper
# Compiling needs a C++ compiler. Where there is none, the game runs as it always has, and a note says so.
if os.path.exists(os.path.join(os.path.dirname(__file__), 'local.py')):
    from local import * # type: ignore

game_log = open(os.path.join(os.path.dirname(__file__), 'game.log'), 'w', buffering=1) if write_log else None

def record(entry: dict):
    if game_log is not None:
        game_log.write(json.dumps(entry, separators=(',', ':')) + "\n") # flushed at every line

def rounded(values: torch.Tensor, digits: int = 1) -> list: # a tensor as nested lists of rounded numbers
    return values.double().round(decimals=digits).tolist() # as doubles, so that each number is written out short

def send(message: dict):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()

inbox: queue.Queue = queue.Queue()
unattended_time = 600 # seconds of game played whether or not a player is connected. After that, the game waits for one

# Each message can be held until a fixed delay after its step's tick, and a thread sends it then. That evens out
# the sending when some steps take longer than others. The client now shows the world a little in the past and
# smooths over late arrivals itself, so no delay is needed here.
send_delay = 0.0 # seconds from a step's tick to its messages being sent
outbox: queue.Queue = queue.Queue() # (when to send, message), in the order they are to be sent

timing_interval = 10 # seconds of game between the lines of timings

# Timing keeps how long the steps and the bots' thoughts take, and makes a line of it, all in milliseconds:
#   steps: how many were played, their mean and longest time, and the furthest that one began behind its tick
#   thoughts: how many there were, their mean and longest time from beginning to done, how many were not done
#             when their choices were due, and the longest that the game then waited for one
class Timing:
    def __init__(self):
        self.clear()
    def clear(self):
        self.steps: list[float] = [] # seconds each step took
        self.behind = 0.0 # seconds
        self.thoughts: list[float] = [] # seconds each thought took
        self.late = 0
        self.wait = 0.0 # seconds
        self.slowest: tuple[float, int, list[float]] = (0.0, 0, []) # the longest step, its place, and its parts
        self.slow_places = [0] * choice_stride # for each place in the cycle, the steps that took longer than a tick
        self.slower_places = [0] * choice_stride # the same for the steps that took longer than two ticks
    # add_step keeps the time of a step that has just been played.
    #   began: when its work started.  tick: when it was due.  place: where it is in the cycle of choice_stride steps
    #   waited: seconds spent waiting for a late thought.  entered, left: when step(sim) was called, and returned
    def add_step(self, began: float, tick: float, place: int, waited: float, entered: float, left: float):
        ended = time.perf_counter()
        self.steps.append(ended - began)
        self.behind = max(self.behind, began - tick)
        if ended - began > time_step:
            self.slow_places[place] += 1
        if ended - began > 2 * time_step:
            self.slower_places[place] += 1
        if ended - began > self.slowest[0]: # its parts: before the step, waiting, in the step, and after it
            self.slowest = (ended - began, place, [entered - began - waited, waited, left - entered, ended - left])
    def watch(self, thought: Future, began: float): # a thought that has just begun. Its time is kept when it is done
        thought.add_done_callback(lambda _: self.thoughts.append(time.perf_counter() - began))
    def await_thought(self, thought: Future) -> float: # a thought whose choices are due. Gives the seconds waited
        began = time.perf_counter()
        if thought.done():
            return 0.0
        self.late += 1
        thought.result() # the step would wait here itself
        waited = time.perf_counter() - began
        self.wait = max(self.wait, waited)
        return waited
    def slow_line(self) -> str: # where the time of the longest step went, and where in the cycle the slow steps fall
        _, place, parts = self.slowest
        before, waited, inside, after = (f"{1000 * part:.1f}" for part in parts)
        slowest = f"place {place} of the cycle, {before} ms before the step, {waited} waiting for the thought"
        slowest += f", {inside} in the step, {after} after"
        def by_place(counts: list[int]) -> str: # the places that have any, each with its count
            return ", ".join(f"{place}: {count}" for place, count in enumerate(counts) if count) or "none"
        slow = f"steps over {1000 * time_step:.0f} ms, by place: {by_place(self.slow_places)}"
        slower = f"over {2000 * time_step:.0f} ms: {by_place(self.slower_places)}"
        return f"slowest step: {slowest} | {slow} | {slower}"
    def line(self) -> str:
        mean = lambda values: 1000 * sum(values) / max(1, len(values))
        steps = f"{len(self.steps)} steps, mean {mean(self.steps):.1f} ms, longest {1000 * max(self.steps):.1f}"
        steps += f", furthest behind {1000 * self.behind:.1f}"
        if not think_apart:
            return f"timing: {steps} | the bots think within the step"
        thoughts = f"{len(self.thoughts)} thoughts, mean {mean(self.thoughts):.1f} ms"
        thoughts += f", longest {1000 * max(self.thoughts, default=0):.1f}"
        return f"timing: {steps} | {thoughts}, {self.late} late, longest wait {1000 * self.wait:.1f}"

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

torch.set_num_threads(1) # one world is too small for more to help. Set before compiling, which depends on it
sim = Simulation(world_count=1)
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

# What is compiled is run once here, so that the compiling is done before the game begins and no step waits for it.
def has_compiler() -> bool:
    found = any(shutil.which(name) for name in ('g++', 'c++', 'cl'))
    if not found:
        log("no C++ compiler was found, so nothing is compiled")
    return found

def prepare_physics():
    log("compiling the physics, which can take a minute the first time")
    try:
        fast_advance = torch.compile(advance)
        fast_advance(copy.deepcopy(sim)) # on a copy of the world, which is left as it was
        sim.advance = fast_advance
    except Exception as error: # the game is still played, with the physics as it always was
        log(f"the physics could not be compiled, so it is not: {type(error).__name__}")

# get_fast_think gives a compiled copy of a model's think. The thinking is first traced: run once on what one kind
# of agent thinks from, with every operation written down, those of the gradient among them. What is compiled is
# that list, which has no gradient left to take. The list holds the model's weights and the sizes of its inputs as
# they are now, so it is made after the checkpoint is loaded. The weights are frozen first: nothing trains here,
# and the compiler would otherwise try to differentiate the list again.
def get_fast_think(model: Bot, insight: Insight) -> Callable[..., tuple[Tensor, Bundle, Bundle, Tensor]]:
    model.requires_grad_(False)
    def think(archive: Archive, memories1: Bag, memories2: Bag): # a plain function, which the tracing needs
        return model.think(archive, memories1, memories2)
    compiled = torch.compile(make_fx(think)(*insight))
    def fast_think(archive: Archive, memories1: Bag, memories2: Bag): # a plain function again: what is compiled is
        return compiled(archive, memories1, memories2) # a module, which a model would take in as a part of itself
    return fast_think

def prepare_thinking():
    log("compiling the thinking, which can take a minute the first time")
    try:
        models = (sim.harvester_model, sim.attacker_model)
        fast_thinks = [get_fast_think(model, insight) for model, insight in zip(models, gather(sim))]
        for fast_think, insight in zip(fast_thinks, gather(sim)): # run where the bots will think: what is compiled
            if sim.worker: # is kept for the thread it was compiled in, and would be compiled again in another
                sim.worker.submit(fast_think, *insight).result()
            else:
                fast_think(*insight)
        for model, fast_think in zip(models, fast_thinks):
            model.think = fast_think
    except Exception as error: # the bots still think, as they always did
        log(f"the thinking could not be compiled, so it is not: {type(error).__name__}")

compiler = (compile_physics or compile_thinking) and has_compiler()
if compiler and compile_physics:
    prepare_physics()
if think_apart:
    sim.worker = ThreadPoolExecutor(max_workers=1) # the bots think here while the physics goes on
if compiler and compile_thinking:
    prepare_thinking()

def main():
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
    watched = False # whether anyone is observing the game, as the last message of actions said
    timing = Timing()
    while True:
        while not inbox.empty():
            message = inbox.get()
            kind = message.get("type")
            if kind == "quit":
                return
            if kind == "actions":
                watched = message.get("watched") is True # whether anyone is observing the game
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
        attended = bool(piloted.any()) or watched # someone is playing or observing
        waiting = sim.step_count * time_step >= unattended_time and not attended
        if waiting != paused:
            paused = waiting
            record({"type": "event", "step": sim.step_count, "event": "pause" if paused else "resume"})
            log(f"{'paused, waiting for a player' if paused else 'resumed'} at step {sim.step_count}")
        if paused: # nothing is played and nothing is sent
            time.sleep(time_step)
            next_tick = time.perf_counter() # so the game resumes at its own pace, with no steps to catch up
            continue
        began = time.perf_counter() # when the work of this step starts
        sim.pilot[0,:] = torch.where(piloted, player_actions, -1)
        send_time = next_tick + send_delay # when this step's messages go out
        step_count = sim.step_count # the step about to be taken
        thinking = step_count % choice_stride == 0 # the bots begin to think on this step
        before_position = sim.position[0, sim.agent_ids].clone() # (agents, 2), where a death at this step happens
        before_charge = sim.charge[0].clone() # (stars,)
        if thinking and write_log: # the world as the bots are about to see it
            state = {
                "type": "state", "step": step_count,
                "positions": rounded(sim.position[0, mover_ids]), # of every orb but the stars, in the order of init
                "velocities": rounded(sim.velocity[0, sim.agent_ids]), # of the agents
                "blade_velocities": rounded(sim.velocity[0, sim.blade_ids]),
                "charges": rounded(sim.charge[0], 3), "scores": rounded(sim.score[0], 2),
                "piloted": piloted.nonzero().flatten().tolist(), # the agents a player is steering
                "grace": (sim.grace[0] > 0).nonzero().flatten().tolist(), # the agents in their grace period
            }
        waited = 0.0 # seconds spent waiting for a late thought, which only the timing measures
        if write_timing and step_count % choice_stride == think_delay and isinstance(sim.thought, Future):
            waited = timing.await_thought(sim.thought)
        entered = time.perf_counter()
        step(sim)
        left = time.perf_counter()
        if write_timing and thinking and isinstance(sim.thought, Future):
            timing.watch(sim.thought, began)
        if step_count % choice_stride == think_delay and write_log: # what the bots made of it has just taken effect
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
        positions = rounded(sim.position[0, mover_ids], 2) # of every orb but the stars
        charges, scores = rounded(sim.charge[0], 3), rounded(sim.score[0], 2)
        update = {"type": "state", "step": sim.step_count, "positions": positions, "charges": charges, "scores": scores}
        outbox.put((send_time, update)) # the step says when the state was, so the client can place it in time
        if write_timing:
            # next_tick is still the tick of the step just played
            timing.add_step(began, next_tick, step_count % choice_stride, waited, entered, left)
            if sim.step_count % round(timing_interval / time_step) == 0:
                log(timing.line())
                log(timing.slow_line())
                timing.clear()
        now = time.perf_counter()
        next_tick = max(next_tick + time_step, now - 0.25)
        time.sleep(max(0.0, next_tick - now))

if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, BrokenPipeError):
        pass
