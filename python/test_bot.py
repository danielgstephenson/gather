# Checks that the new model respects a global turn. It covers encode1, recall, the rings and the heads.
# Run it with no arguments: python test_bot.py

import math
import torch
from torch import Tensor
from config import *
from equivariance import Bundle, join, pack, turn
from memory import Bag, Ring
from bot import Bot
from observe import Archive
from reset import reset
from simulation import Simulation, step
from test_observe import turn_archive, turn_tokens

torch.manual_seed(0)
world_count = 200
angles = [0.3, math.pi / 4, 2.0, math.pi, 5.1]
failures = []

def check(name: str, passed: bool):
    print(('ok      ' if passed else 'FAILED  ') + name)
    if not passed: failures.append(name)

def close(first: Tensor, second: Tensor) -> bool: # equal to within rounding
    return bool((first - second).abs().max() <= 1e-3 * (1 + second.abs().max()))

def differ(first: Tensor, second: Tensor) -> bool: # clearly not equal
    return bool((first - second).abs().max() > 1e-2)

sim = Simulation(world_count, 50)
reset(sim, torch.ones(world_count, dtype=torch.bool))
for _ in range(100): step(sim) # some play with the present model, so that the observations are varied
archive = sim.observation
for name in ('hazards', 'harvesters', 'attackers'):
    if bool(getattr(archive, name)[..., -1].any()): continue
    made = torch.randn_like(getattr(archive, name)) # none of them in view: make some up, with anything for the vectors
    made[..., -1] = (torch.rand_like(made[..., -1]) < 0.6).to(made.dtype) # most of them seen
    archive = archive._replace(**{name: made * made[..., -1:]}) # a hidden token is all zeros
bot = Bot()
count = sum(p.numel() for p in bot.parameters())
print(f'parameters: {count}')

# encode1
summary = bot.encode1(archive)
joined = join(summary)
check('encode1: 32 scalars and 16 vectors for each observation',
      summary.scalars.shape == (joined.shape[0], 32) and summary.vectors.shape == (joined.shape[0], 16))
check('encode1: a fixed overall magnitude', close(joined.norm(dim=-1), torch.full((joined.shape[0],), 8.0)))
check('encode1: the vectors are not all zero', differ(summary.vectors.abs(), torch.zeros(())))
for angle in angles:
    after = bot.encode1(turn_archive(archive, angle))
    expected = turn(summary, angle)
    check(f'encode1: follows a global turn by {angle:.2f}',
          close(after.scalars, expected.scalars) and close(after.vectors, expected.vectors))

def changed(other: Archive) -> bool: # whether the summary of another archive differs from the summary of this one
    return differ(join(bot.encode1(other)), joined)

kinds = (('stars', star_scalar_count), ('rocks', rock_scalar_count), ('boundary', boundary_scalar_count),
         ('hazards', hazard_scalar_count), ('harvesters', other_agent_scalar_count),
         ('attackers', other_agent_scalar_count))
for name, scalar_count in kinds:
    tokens = getattr(archive, name)
    turned = turn_tokens(tokens, scalar_count, 1.0)
    check(f'encode1: notices a turn of the {name} alone', changed(archive._replace(**{name: turned})))
    noise = torch.where(tokens[..., -1:] < 0.5, torch.randn_like(tokens), tokens) # anything at all in a hidden token
    noise[..., -1] = tokens[..., -1] # but the same seen flags
    check(f'encode1: ignores what a hidden token of the {name} holds', not changed(archive._replace(**{name: noise})))
for name in ('stars', 'rocks', 'hazards', 'harvesters', 'attackers'):
    tokens = getattr(archive, name)
    order = torch.randperm(tokens.shape[2])
    check(f'encode1: ignores the order of the {name}', not changed(archive._replace(**{name: tokens[:, :, order]})))
for name in ('stars', 'rocks'):
    tokens = getattr(archive, name)
    raised = tokens.clone()
    raised[..., 0] = raised[..., 0] + 0.5 * raised[..., -1] # the charge or radius of every token in view
    check(f'encode1: notices the scalar of the {name} in view', changed(archive._replace(**{name: raised})))
observer = archive.observer.clone()
observer[..., 0] += 0.5
check('encode1: notices the score', changed(archive._replace(observer=observer)))
check('encode1: notices a turn of the observer alone',
      changed(archive._replace(observer=turn_tokens(archive.observer, observer_scalar_count, 1.0, flagged=False))))
check('encode1: ignores the position and the time',
      not changed(archive._replace(position=archive.position + 100, time=archive.time + 100)))

# recall
batch, width = joined.shape[0], window_width
position = archive.position.flatten(end_dim=-2) # (batch, 2)
time = archive.time.flatten(end_dim=-2) # (batch, 1)

def make_memories(stride: int) -> Bag: # memories made at random places and times before the present, some hidden
    hidden = torch.rand(batch, width) < 0.3
    hidden[: batch // 10] = True # some rows with nothing to recall
    stored = pack(Bundle(torch.randn(batch, width, 32), torch.randn(batch, width, 16, dtype=torch.cfloat)))
    return Bag(summaries=stored,
               position=position[:, None, :] + 300 * torch.randn(batch, width, 2),
               time=time[:, None, :] - stride * time_step * width * torch.rand(batch, width, 1),
               hidden=hidden)

def turn_memories(memories: Bag, angle: float) -> Bag: # the same memories after a global turn by the angle
    position = turn_tokens(memories.position, 0, angle, flagged=False)
    return memories._replace(summaries=turn(memories.summaries, angle), position=position)

def recall(archive: Archive, memories1: Bag, memories2: Bag) -> Tensor: # both recalled summaries, as real numbers
    summary2, summary3 = bot.recall(archive, bot.encode1(archive), memories1, memories2)
    return torch.cat([join(summary2), join(summary3)], dim=-1) # (batch, 128)

def turned_levels(levels: Tensor, angle: float) -> Tensor: # what recall gives, after a global turn of each level
    return torch.cat([turn_tokens(level, 32, angle, flagged=False) for level in levels.chunk(2, dim=-1)], dim=-1)

memories1, memories2 = make_memories(ring_stride1), make_memories(ring_stride2)
check('recall: starts at zero', bool((recall(archive, memories1, memories2) == 0).all()))
for part in (bot.recall2, bot.recall3): # wake the layers that start at zero, or every check below would pass on zeros
    for layer in (part.query_present_scalars, part.out_scalars, part.query_vectors, part.out_vectors):
        torch.nn.init.normal_(layer.weight, std=0.1)
recalled = recall(archive, memories1, memories2)
summary2, summary3 = bot.recall(archive, summary, memories1, memories2)
check('recall: 32 scalars and 16 vectors from each level',
      summary2.scalars.shape == (batch, 32) and summary3.vectors.shape == (batch, 16))
check('recall: both levels give something once awake',
      differ(join(summary2), torch.zeros(())) and differ(join(summary3), torch.zeros(())))
for angle in angles:
    turned = (turn_memories(memories1, angle), turn_memories(memories2, angle))
    after = bot.recall(turn_archive(archive, angle), turn(summary, angle), *turned)
    check(f'recall: follows a global turn by {angle:.2f}', all(close(a.scalars, turn(b, angle).scalars)
          and close(a.vectors, turn(b, angle).vectors) for a, b in zip(after, (summary2, summary3))))
check('recall: a turn of the memories alone changes the weights', # seen in the scalars, which a turn leaves alone
      differ(recall(archive, turn_memories(memories1, 1.0), turn_memories(memories2, 1.0))[:, :32], recalled[:, :32]))
check('recall: a turn of the present alone changes the weights', # seen in the scalars, as for the memories
      differ(recall(turn_archive(archive, 1.0), memories1, memories2)[:, :32], recalled[:, :32]))
check('recall: notices a turn of the first bag alone',
      differ(recall(archive, turn_memories(memories1, 1.0), memories2), recalled))
check('recall: notices a turn of the second bag alone',
      differ(recall(archive, memories1, turn_memories(memories2, 1.0)), recalled))

def noisy(memories: Bag) -> Bag: # anything at all in the hidden memories
    mask = memories.hidden[..., None]
    scalars, vectors = memories.summaries
    summaries = Bundle(torch.where(mask, torch.randn_like(scalars), scalars),
                       torch.where(mask, torch.randn_like(vectors), vectors))
    return memories._replace(summaries=summaries,
                        position=torch.where(mask, torch.randn_like(memories.position), memories.position),
                        time=torch.where(mask, torch.randn_like(memories.time), memories.time))

def shuffled(memories: Bag) -> Bag: # the same memories in another order
    order = torch.randperm(width)
    summaries = Bundle(memories.summaries.scalars[:, order], memories.summaries.vectors[:, order])
    return Bag(summaries, memories.position[:, order], memories.time[:, order], memories.hidden[:, order])

check('recall: ignores what a hidden memory holds',
      close(recall(archive, noisy(memories1), noisy(memories2)), recalled))
check('recall: ignores the order of the memories',
      close(recall(archive, shuffled(memories1), shuffled(memories2)), recalled))
shift = torch.tensor([300.0, -200.0])
moved_archive = archive._replace(position=archive.position + shift)
moved = [memories._replace(position=memories.position + shift) for memories in (memories1, memories2)]
check('recall: ignores a shift of every position', close(recall(moved_archive, *moved), recalled))
later = [memories._replace(time=memories.time + 64) for memories in (memories1, memories2)]
check('recall: ignores a shift of every time',
      close(recall(archive._replace(time=archive.time + 64), *later), recalled))
further = memories1._replace(position=position[:, None, :] + 2 * (memories1.position - position[:, None, :]))
check('recall: how far away the memories were made changes the weights', # seen in the scalars, which hold no offset
      differ(recall(archive, further, memories2)[:, :32], recalled[:, :32]))
older = memories1._replace(time=memories1.time - 3 * ring_stride1 * time_step)
check('recall: notices when the memories were made', differ(recall(archive, older, memories2), recalled))
none = [memories._replace(hidden=torch.ones_like(memories.hidden)) for memories in (memories1, memories2)]
empty = recall(archive, *none)
check('recall: nothing to recall gives the same whatever the present', close(empty, empty[:1].expand_as(empty)))
check('recall: a bot at the place of a memory gives finite numbers', bool(recall(
      archive, memories1._replace(position=position[:, None, :].expand(-1, width, -1)), memories2).isfinite().all()))

# the rings
def made_at(tick: int) -> tuple[Bundle, Tensor, Tensor]: # a different summary, place and time for every tick
    return Bundle(summary.scalars + tick, summary.vectors * (tick + 1)), archive.position + tick, archive.time + tick

stride = ring_stride1
everyone = torch.ones(agent_count, dtype=torch.bool) # (agents,), the rings are tested with every agent at once
ring = Ring(world_count, 32, 16, stride)
check('ring: nothing is remembered at first', bool(ring.read_all(0, everyone).hidden.all()))
check('ring: a memory is due at every stride', ring.is_due(3 * stride) and not ring.is_due(3 * stride + 1))
last = memory_size + 5 # more ticks than the ring has slots, so the oldest are overwritten
for tick in range(last + 1):
    ring.write(tick * stride, *made_at(tick), everyone)
memories = ring.read_all(last * stride + 1, everyone) # just after the last memory was written
check('ring: a bag is a window of memories', memories.summaries.scalars.shape == (batch, window_width, 32)
      and memories.summaries.vectors.shape == (batch, window_width, 16) and memories.summaries.vectors.is_complex()
      and not bool(memories.hidden.any()))
def holds(memories: Bag, k: int, tick: int) -> bool: # whether the bag's memory k is the one made at the tick
    made, place, when = made_at(tick)
    kept = memories.summaries
    return (close(kept.scalars[:, k], made.scalars) and close(kept.vectors[:, k], made.vectors)
            and close(memories.position[:, k], place.flatten(end_dim=1))
            and close(memories.time[:, k], when.flatten(end_dim=1)))

newest_first = all(holds(memories, k, last - k) for k in range(window_width))
check('ring: the bag holds what was written, the newest memory first', newest_first)
at_write = ring.read_all(last * stride, everyone) # at the step of the last write, which comes after the bot has thought
check('ring: a bag holds only memories from before its step', holds(at_write, 0, last - 1))
earlier = ring.read_all((last - 8) * stride + 1, everyone) # the bag of eight ticks ago, as training reads it
check('ring: an earlier bag can still be read',
      holds(earlier, 0, last - 8) and holds(earlier, window_width - 1, last - 8 - window_width + 1))
young = Ring(world_count, 32, 16, stride)
for tick in range(4):
    young.write(tick * stride, *made_at(tick), everyone)
few = young.read_all(3 * stride + 1, everyone)
check('ring: slots never written are hidden', bool((~few.hidden[:, :4]).all()) and bool(few.hidden[:, 4:].all()))
chosen = torch.arange(world_count) < 10
ring.clear(chosen)
cleared = ring.read_all(last * stride + 1, everyone).hidden.unflatten(0, (world_count, agent_count))
check('ring: a cleared world forgets everything, and no other does',
      bool(cleared[chosen].all()) and not bool(cleared[~chosen].any()))
turned_ring = Ring(world_count, 32, 16, stride)
for tick in range(last + 1):
    made, place, when = made_at(tick)
    turned_place = turn_tokens(place, 0, 1.0, flagged=False)
    turned_ring.write(tick * stride, turn(made, 1.0), turned_place, when, everyone)
ring.hidden[:] = turned_ring.hidden # undo the clearing
memories, turned = ring.read_all(last * stride + 1, everyone), turned_ring.read_all(last * stride + 1, everyone)
expected = turn_memories(memories, 1.0)
check('ring: writing turned summaries gives the turned bag',
      close(turned.summaries.vectors, expected.summaries.vectors) and close(turned.position, expected.position))
check('recall: reads the bags of a ring, and follows a global turn of them',
      close(recall(turn_archive(archive, 1.0), turned, turned), turned_levels(recall(archive, memories, memories), 1.0))
      and differ(recall(archive, memories, memories), torch.zeros(())))

# the heads
def turned_inputs(angle: float) -> tuple[Archive, Bag, Bag]: # the present and both bags after a global turn
    return turn_archive(archive, angle), turn_memories(memories1, angle), turn_memories(memories2, angle)

def get_advantage(inputs: tuple[Archive, Bag, Bag]) -> Tensor: # (batch, actions)
    return bot.advantage(bot.summarize(*inputs))

inputs = (archive, memories1, memories2)
lead = archive.observer.shape[:-1] # (worlds, agents)
value = bot.value(*inputs)
check('value: one for each agent', value.shape == lead)
check('advantage: one for each action, all zero at the start',
      get_advantage(inputs).shape == (batch, action_count) and bool((get_advantage(inputs) == 0).all()))
choice, token1, token2 = bot.think(*inputs)
counts = torch.bincount(choice.flatten(), minlength=action_count)
check('think: with every advantage equal, the choices are spread over all the actions',
      bool((counts >= batch // 30).all()))
for head in (bot.stop_head, bot.thrust_head): # wake the layers that start at zero, as for the recall
    torch.nn.init.normal_(head.net[-1].weight, std=0.3)
advantage = get_advantage(inputs)
for angle in angles:
    check(f'value: ignores a global turn by {angle:.2f}', close(bot.value(*turned_inputs(angle)), value))
    check(f'advantage of stopping: ignores a global turn by {angle:.2f}',
          close(get_advantage(turned_inputs(angle))[:, 0], advantage[:, 0]))
for eighths in (1, 2, 4, 7):
    after = get_advantage(turned_inputs(eighths * math.pi / 4))[:, 1:]
    check(f'advantage of each thrust: {eighths} eighths of a turn moves it {eighths} thrusts along',
          close(after, advantage[:, 1:].roll(eighths, dims=1)))
other = get_advantage(turned_inputs(0.3))[:, 1:]
check('advantage of each thrust: a turn that is not a number of eighths is no such move',
      all(differ(other, advantage[:, 1:].roll(k, dims=1)) for k in range(8)))
check('advantage of each thrust: the thrusts differ', differ(advantage[:, 1:], advantage[:, 1:2].expand(-1, 8)))
check('value: notices a turn of the memories alone', differ(bot.value(archive, *turned_inputs(1.0)[1:]), value))
check('value: notices a turn of the present alone',
      differ(bot.value(turned_inputs(1.0)[0], memories1, memories2), value))

with torch.no_grad(): # shift the advantage of stopping so that about half the agents stop, whatever the random weights
    bot.stop_head.net[-1].bias += (advantage[:, 1:].max(dim=-1).values - advantage[:, 0]).median()
advantage = get_advantage(inputs)
chosen = advantage.argmax(dim=-1).reshape(lead)
greatest = advantage.max(dim=-1).values.reshape(lead)
check('Q: the value plus the advantage of the action', close(bot.Q(*inputs, chosen), value + greatest))
choice, token1, token2 = bot.think(*inputs)
top = advantage.topk(2, dim=-1).values
clear = ((top[:, 0] - top[:, 1]) > 1e-3).reshape(lead) # where rounding cannot change which action is best
check('think: with no tie, the choice is the action with the greatest advantage',
      bool((choice == chosen)[clear].all()) and bool(clear.float().mean() > 0.9))
summary1 = bot.encode1(archive)
check('think: the first token is the present summary', close(join(token1), join(summary1)))
check('think: the second token adds what level 2 recalled',
      close(join(token2), join(summary1) + join(bot.recall(archive, summary1, memories1, memories2)[0])))
check('think: nothing it returns carries a gradient',
      not (token1.scalars.requires_grad or token2.vectors.requires_grad))
for eighths in (1, 3):
    turned_choice = bot.think(*turned_inputs(eighths * math.pi / 4))[0]
    expected = torch.where(choice == 0, 0, (choice - 1 + eighths) % 8 + 1) # stop stays, and a thrust moves along
    check(f'think: {eighths} eighths of a turn moves the chosen thrust {eighths} along, and leaves a stop alone',
          bool((turned_choice == expected)[clear].all()) and bool(clear.float().mean() > 0.9))
check('think: some agents choose to stop and some to thrust', bool((choice == 0).any()) and bool((choice > 0).any()))

# training
check('only real parameters', all(not p.is_complex() for p in bot.parameters()))
optimizer = torch.optim.AdamW(bot.parameters(), lr=1e-3, fused=True)
before = [p.detach().clone() for p in bot.parameters()]
target = torch.randn(lead)
action = torch.randint(0, action_count, lead)
loss = (bot.Q(*inputs, action) - target).square().mean() + (bot.value(*inputs) - target).square().mean()
optimizer.zero_grad()
loss.backward()
for name, part in bot.named_children():
    gradients = [p.grad for p in part.parameters()]
    reached = all(g is not None and bool(g.isfinite().all()) and bool(g.abs().sum() > 0) for g in gradients)
    check(f'the gradient reaches every parameter of {name}', reached)
optimizer.step()
moved = all(bool((p.detach() != b).any()) for p, b in zip(bot.parameters(), before))
check(f'the fused optimiser takes a step on {device.type}', moved)
check('encode1: still follows a global turn after the step',
      close(join(bot.encode1(turn_archive(archive, 1.0))), join(turn(bot.encode1(archive), 1.0))))
after = recall(turn_archive(archive, 1.0), turn_memories(memories1, 1.0), turn_memories(memories2, 1.0))
check('recall: still follows a global turn after the step',
      close(after, turned_levels(recall(archive, memories1, memories2), 1.0)))
check('value: still ignores a global turn after the step', close(bot.value(*turned_inputs(1.0)), bot.value(*inputs)))
after = get_advantage(turned_inputs(math.pi / 4))[:, 1:]
check('advantage of each thrust: still moves along with a turn after the step',
      close(after, get_advantage(inputs)[:, 1:].roll(1, dims=1)))

print(f'\n{len(failures)} failed' if failures else '\nall passed')
