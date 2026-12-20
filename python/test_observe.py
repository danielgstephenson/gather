# Checks that observations hold their scalars first and their vectors after, and that they respect a global turn.
# Run it with no arguments: python test_observe.py

import math
import torch
from torch import Tensor
from config import *
from equivariance import join, turn
from bot import read
from observe import Archive, observe
from reset import reset
from simulation import Simulation, step

def turn_tokens(tokens: Tensor, scalar_count: int, angle: float, flagged: bool = True) -> Tensor: # the same layout back
    bundle, _ = read(tokens, scalar_count, flagged)
    turned = join(turn(bundle, angle))
    return torch.cat([turned, tokens[..., -1:]], dim=-1) if flagged else turned

def turn_archive(archive: Archive, angle: float) -> Archive: # the same observations after a global turn by the angle
    return Archive(
        observer=turn_tokens(archive.observer, observer_scalar_count, angle, flagged=False),
        boundary=turn_tokens(archive.boundary, boundary_scalar_count, angle),
        stars=turn_tokens(archive.stars, star_scalar_count, angle),
        rocks=turn_tokens(archive.rocks, rock_scalar_count, angle),
        hazards=turn_tokens(archive.hazards, hazard_scalar_count, angle),
        harvesters=turn_tokens(archive.harvesters, other_agent_scalar_count, angle),
        attackers=turn_tokens(archive.attackers, other_agent_scalar_count, angle),
        position=turn_tokens(archive.position, 0, angle, flagged=False),
        time=archive.time)

def turn_simulation(sim: Simulation, angle: float): # turns every orb about the centre of its world, in place
    for name in ('position', 'velocity'):
        vectors = getattr(sim, name) # (worlds, orbs, 2)
        setattr(sim, name, turn_tokens(vectors, 0, angle, flagged=False))
    sim.observation = observe(sim)

if __name__ == '__main__':
    torch.manual_seed(0)
    world_count = 200
    angles = [0.3, math.pi / 4, 2.0, math.pi, 5.1]
    failures = []

    def check(name: str, passed: bool):
        print(('ok      ' if passed else 'FAILED  ') + name)
        if not passed: failures.append(name)

    def close(first: Tensor, second: Tensor) -> bool: # equal to within rounding
        return bool((first - second).abs().max() <= 1e-4 * (1 + second.abs().max()))

    def same(first: Archive, second: Archive) -> bool:
        return all(close(a, b) for a, b in zip(first, second))

    sim = Simulation(world_count, 50)
    reset(sim, torch.ones(world_count, dtype=torch.bool))
    for _ in range(100): step(sim) # some play, so that scores, charges and blades are not at their starting values
    archive = sim.observation
    own_position = sim.position[:, sim.agent_ids] # (worlds, agents, 2)
    own_velocity = sim.velocity[:, sim.agent_ids]

    def as_complex(pair: Tensor) -> Tensor: # (..., 2) real to (...) complex
        return torch.complex(pair[..., 0], pair[..., 1])

    # the observer
    observer, _ = read(archive.observer, observer_scalar_count, flagged=False)
    check('observer: 1 scalar and 3 vectors', observer.scalars.shape[-1] == 1 and observer.vectors.shape[-1] == 3)
    check('observer: the scalar is the score', close(observer.scalars[..., 0], score_scale * sim.score))
    velocity = as_complex(own_velocity / max_speed)
    check('observer: the first vector is the velocity', close(observer.vectors[..., 0], velocity))
    blade_offset = as_complex((sim.position[:, sim.blade_ids] - own_position) / view_radius)
    check('observer: the second vector is the offset to the blade', close(observer.vectors[..., 1], blade_offset))
    blade_velocity = as_complex(sim.velocity[:, sim.blade_ids] / max_speed)
    check('observer: the third vector is the velocity of the blade', close(observer.vectors[..., 2], blade_velocity))

    # the nearest orbs of one kind, worked out again from the simulation: nearest edge first, cut to the slots
    def nearest(ids: Tensor, radius: Tensor, slots: int) -> tuple[Tensor, Tensor, Tensor]:
        offset = sim.position[:, None, ids] - own_position[:, :, None, :] # (worlds, agents, orbs, 2)
        distance = offset.norm(dim=-1) - radius[:, None, :] # (worlds, agents, orbs), to the edge
        order = distance.argsort(dim=-1)[..., :slots] # (worlds, agents, slots)
        seen = torch.take_along_dim(distance, order, dim=-1) < view_radius
        pick = order[..., None].expand(*order.shape, 2)
        return order, seen, as_complex(torch.take_along_dim(offset, pick, dim=2) / view_radius)

    # the stars
    stars, star_hidden = read(archive.stars, star_scalar_count)
    order, seen, offset = nearest(sim.star_ids, sim.collection_radius, star_view_count)
    charge = torch.take_along_dim(sim.charge[:, None, :].expand(-1, agent_count, -1), order, dim=-1)
    check('stars: 1 scalar and 1 vector', stars.scalars.shape[-1] == 1 and stars.vectors.shape[-1] == 1)
    check('stars: hidden exactly when no part is in view', bool((star_hidden == ~seen).all()) and bool(seen.any()))
    check('stars: the scalar is the charge', close(stars.scalars[..., 0][seen], charge[seen]))
    check('stars: the vector is the offset', close(stars.vectors[..., 0][seen], offset[seen]))
    check('stars: a hidden token is all zeros', bool((archive.stars[star_hidden] == 0).all()))

    # the rocks
    rocks, rock_hidden = read(archive.rocks, rock_scalar_count)
    rock_radius = sim.radius[:, sim.rock_ids]
    order, seen, offset = nearest(sim.rock_ids, rock_radius, rock_view_count)
    radius = torch.take_along_dim(rock_radius[:, None, :].expand(-1, agent_count, -1), order, dim=-1) / view_radius
    rock_velocity = sim.velocity[:, None, sim.rock_ids].expand(-1, agent_count, -1, -1) / max_speed
    velocity = as_complex(torch.take_along_dim(rock_velocity, order[..., None].expand(*order.shape, 2), dim=2))
    check('rocks: 1 scalar and 2 vectors', rocks.scalars.shape[-1] == 1 and rocks.vectors.shape[-1] == 2)
    check('rocks: hidden exactly when no part is in view', bool((rock_hidden == ~seen).all()) and bool(seen.any()))
    check('rocks: the scalar is the radius', close(rocks.scalars[..., 0][seen], radius[seen]))
    check('rocks: the first vector is the offset', close(rocks.vectors[..., 0][seen], offset[seen]))
    check('rocks: the second vector is the velocity', close(rocks.vectors[..., 1][seen], velocity[seen]))
    check('rocks: a hidden token is all zeros', bool((archive.rocks[rock_hidden] == 0).all()))

    # the hazards
    hazards, hazard_hidden = read(archive.hazards, hazard_scalar_count)
    slots = min(hazard_view_count, hazard_count) # the tokens that can hold a hazard
    check('hazards: no scalars and 2 vectors', hazards.scalars.shape[-1] == 0 and hazards.vectors.shape[-1] == 2)
    check('hazards: as many tokens as the view count', archive.hazards.shape[2] == hazard_view_count)
    check('hazards: a hidden token is all zeros', bool((archive.hazards[hazard_hidden] == 0).all()))
    check('hazards: a token beyond the number of hazards is hidden', bool(hazard_hidden[..., slots:].all()))
    if hazard_count > 0:
        order, seen, offset = nearest(sim.hazard_ids, sim.radius[:, sim.hazard_ids], slots)
        hazard_velocity = sim.velocity[:, None, sim.hazard_ids].expand(-1, agent_count, -1, -1) / max_speed
        velocity = as_complex(torch.take_along_dim(hazard_velocity, order[..., None].expand(*order.shape, 2), dim=2))
        shown = hazards.vectors[:, :, :slots]
        check('hazards: hidden exactly when no part is in view',
              bool((hazard_hidden[..., :slots] == ~seen).all()) and bool(seen.any()))
        check('hazards: the first vector is the offset', close(shown[..., 0][seen], offset[seen]))
        check('hazards: the second vector is the velocity', close(shown[..., 1][seen], velocity[seen]))

    # the other agents of each kind, each with its blade
    def check_others(name: str, tokens: Tensor, kind: Tensor, view_count: int):
        others, other_hidden = read(tokens, other_agent_scalar_count)
        agent_ids, blade_ids = sim.agent_ids[kind], sim.blade_ids[kind] # the agents of that kind and their blades
        slots = min(view_count, len(agent_ids)) # the tokens that can hold an agent of that kind
        check(f'{name}: no scalars and 4 vectors', others.scalars.shape[-1] == 0 and others.vectors.shape[-1] == 4)
        check(f'{name}: as many tokens as the view count', tokens.shape[2] == view_count)
        check(f'{name}: a hidden token is all zeros', bool((tokens[other_hidden] == 0).all()))
        check(f'{name}: a token beyond the number of them is hidden', bool(other_hidden[..., slots:].all()))
        if slots == 0: return
        def from_observer(vectors: Tensor) -> Tensor: # (worlds, observers, others, 2), to each other's orb
            return vectors[:, None, :, :] - own_position[:, :, None, :]
        to_agent = from_observer(sim.position[:, agent_ids])
        to_blade = from_observer(sim.position[:, blade_ids])
        agent_edge = to_agent.norm(dim=-1) - sim.radius[:, None, agent_ids] # each agent has its own radius
        blade_edge = to_blade.norm(dim=-1) - sim.radius[:, None, blade_ids]
        edge = torch.minimum(agent_edge, blade_edge) # (worlds, observers, others), to the nearer of the two
        edge = edge.masked_fill(sim.is_self[None, :, kind], float('inf')) # not itself
        order = edge.argsort(dim=-1)[..., :slots] # (worlds, observers, slots)
        seen = torch.take_along_dim(edge, order, dim=-1) < view_radius
        def pick(vectors: Tensor) -> Tensor: # the same others, in the same order, as complex numbers
            return as_complex(torch.take_along_dim(vectors, order[..., None].expand(*order.shape, 2), dim=2))
        def spread(vectors: Tensor) -> Tensor: # (worlds, others, 2) to (worlds, observers, others, 2)
            return vectors[:, None].expand(-1, agent_count, -1, -1)
        shown = others.vectors[:, :, :slots]
        check(f'{name}: hidden exactly when no part of the agent or its blade is in view',
              bool((other_hidden[..., :slots] == ~seen).all()) and bool(seen.any()))
        check(f'{name}: the first vector is the offset to the agent',
              close(shown[..., 0][seen], pick(to_agent / view_radius)[seen]))
        check(f'{name}: the second vector is its velocity',
              close(shown[..., 1][seen], pick(spread(sim.velocity[:, agent_ids]) / max_speed)[seen]))
        check(f'{name}: the third vector is the offset to its blade',
              close(shown[..., 2][seen], pick(to_blade / view_radius)[seen]))
        check(f'{name}: the fourth vector is the velocity of its blade',
              close(shown[..., 3][seen], pick(spread(sim.velocity[:, blade_ids]) / max_speed)[seen]))
        check(f'{name}: an agent is never one of its own others', # its own offset would be zero
              bool((shown[..., 0].abs()[~other_hidden[..., :slots]] > 0).all()))
        by_blade = seen & (torch.take_along_dim(agent_edge, order, dim=-1) >= view_radius)
        check(f'{name}: shown by the blade alone in {int(by_blade.sum())} cases, with the agent out of view',
              bool((~other_hidden[..., :slots])[by_blade].all()))
    check_others('harvesters', archive.harvesters, sim.is_harvester, harvester_view_count)
    check_others('attackers', archive.attackers, sim.is_attacker, attacker_view_count)

    # the boundary
    boundary, boundary_hidden = read(archive.boundary, boundary_scalar_count)
    gap = sim.world_radius[:, None] - own_position.norm(dim=-1) # (worlds, agents), from the agent to the boundary
    seen = gap < view_radius
    outward = as_complex(own_position / own_position.norm(dim=-1, keepdim=True))
    check('boundary: no scalars and 1 vector', boundary.scalars.shape[-1] == 0 and boundary.vectors.shape[-1] == 1)
    check('boundary: hidden exactly when out of view',
          bool((boundary_hidden[..., 0] == ~seen).all()) and bool(seen.any()))
    check('boundary: the vector points outward, as long as the gap',
          close(boundary.vectors[..., 0, 0][seen], (outward * gap / view_radius)[seen]))

    # a global turn of the archive
    turned = turn_archive(archive, 1.0)
    check('a turned archive keeps its layout', all(a.shape == b.shape for a, b in zip(turned, archive)))
    check('a turned archive keeps its scalars, seen flags and time',
          close(turned.observer[..., 0], archive.observer[..., 0])
          and close(turned.stars[..., [0, -1]], archive.stars[..., [0, -1]])
          and close(turned.rocks[..., [0, -1]], archive.rocks[..., [0, -1]])
          and close(turned.hazards[..., -1], archive.hazards[..., -1])
          and close(turned.harvesters[..., -1], archive.harvesters[..., -1])
          and close(turned.attackers[..., -1], archive.attackers[..., -1])
          and close(turned.boundary[..., -1], archive.boundary[..., -1]) and close(turned.time, archive.time))
    check('a turned archive keeps every magnitude',
          close(turned.position.norm(dim=-1), archive.position.norm(dim=-1))
          and close(turned.rocks[..., 1:3].norm(dim=-1), archive.rocks[..., 1:3].norm(dim=-1)))
    check('a quarter turn takes an offset to the east to the north',
          close(turn_tokens(torch.tensor([0.5, 1.0, 0.0, 1.0]), 1, math.pi / 2), torch.tensor([0.5, 0.0, 1.0, 1.0])))
    check('turning there and back changes nothing', same(turn_archive(turned, -1.0), archive))

    # a global turn of the simulation itself: observing the turned world gives the turned observation
    for angle in angles:
        before = sim.observation
        turn_simulation(sim, angle)
        check(f'observing a world turned by {angle:.2f} gives the turned observation',
              same(sim.observation, turn_archive(before, angle)))

    # the checks must be able to fail
    before = sim.observation
    partly = before._replace(stars=turn_tokens(before.stars, star_scalar_count, 1.0))
    check('a turn of the stars alone is caught', not same(partly, before))
    swapped = before._replace(rocks=before.rocks[..., [1, 2, 0, 3, 4, 5]]) # an offset where the radius should be
    turn_simulation(sim, 1.0)
    check('a token with a vector in the scalar place is caught', not same(sim.observation, turn_archive(swapped, 1.0)))

    print(f'\n{len(failures)} failed' if failures else '\nall passed')
