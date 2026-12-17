# Checks that every piece of equivariance.py respects a global turn of all inputs.
# Run it with no arguments: python test_equivariance.py

import math
import torch
from torch import Tensor
from equivariance import Bundle, EquivariantBlock, EquivariantPool, Gate, Mix
from equivariance import add, concat, get_invariants, join, pack, split, turn

torch.manual_seed(0)
batch = 64
angles = [0.3, math.pi / 4, 2.0, math.pi, 5.1]
failures = []

def check(name: str, passed: bool):
    print(('ok      ' if passed else 'FAILED  ') + name)
    if not passed: failures.append(name)

def close(first: Tensor, second: Tensor) -> bool: # equal to within rounding
    return bool((first - second).abs().max() <= 1e-4 * (1 + second.abs().max()))

def sample(scalar_count: int, vector_count: int) -> Bundle:
    return Bundle(torch.randn(batch, scalar_count), torch.randn(batch, vector_count, dtype=torch.cfloat))

def follows(function, bundle: Bundle) -> bool: # a global turn of the input turns the output's vectors and nothing else
    before = function(bundle)
    for angle in angles:
        after = function(turn(bundle, angle))
        expected = turn(before, angle)
        if not (close(after.scalars, expected.scalars) and close(after.vectors, expected.vectors)): return False
    return True

def turn_one(bundle: Bundle, channel: int, angle: float) -> Bundle: # only one input vector turned
    vectors = bundle.vectors.clone()
    vectors[..., channel] = vectors[..., channel] * torch.polar(torch.tensor(1.0), torch.tensor(angle))
    return Bundle(bundle.scalars, vectors)

bundle = sample(5, 4)

# join and split
joined = join(bundle)
check('join gives one real tensor of the expected size', joined.shape == (batch, 5 + 2 * 4) and not joined.is_complex())
again = split(joined, 5)
check('split undoes join', close(again.scalars, bundle.scalars) and close(again.vectors, bundle.vectors))
odd = split(torch.arange(5.0), 1) # one scalar, so the pairs start at an odd place in the tensor
check('split works whatever the number of scalars', close(odd.scalars, torch.tensor([0.0]))
      and close(odd.vectors, torch.tensor([1 + 2j, 3 + 4j])))
beside = concat([bundle, bundle], dim=-1)
check('concat puts scalars beside scalars and vectors beside vectors',
      beside.scalars.shape == (batch, 10) and beside.vectors.shape == (batch, 8)
      and close(beside.vectors[:, 4:], bundle.vectors))
total = add(bundle, bundle)
check('add works lane by lane', close(total.scalars, 2 * bundle.scalars) and close(total.vectors, 2 * bundle.vectors))

# turn
check('a turn leaves scalars alone', close(turn(bundle, 1.0).scalars, bundle.scalars))
check('a turn keeps every magnitude', close(turn(bundle, 1.0).vectors.abs(), bundle.vectors.abs()))
check('a quarter turn takes east to north', close(turn(Bundle(torch.zeros(1), torch.ones(1, dtype=torch.cfloat)),
      math.pi / 2).vectors, torch.tensor([1j])))
check('two turns add', close(turn(turn(bundle, 0.4), 0.9).vectors, turn(bundle, 1.3).vectors))

# invariants
invariants = get_invariants(bundle.vectors)
check('invariants are real, as many as the square of the number of vectors',
      invariants.shape == (batch, 16) and not invariants.is_complex())
check('invariants ignore a global turn',
      all(close(get_invariants(turn(bundle, a).vectors), invariants) for a in angles))
check('invariants notice a turn of one vector',
      not close(get_invariants(turn_one(bundle, 1, 1.0).vectors), invariants))
check('invariants of zero vectors are zero', bool((get_invariants(torch.zeros(3, 4, dtype=torch.cfloat)) == 0).all()))
east, north = torch.tensor([1.0 + 0j]), torch.tensor([0.0 + 1j])
left = get_invariants(torch.stack([north, east], dim=-1)) # north against east: squares, then real and imaginary parts
check('north lies to the left of east: no real part, positive imaginary part',
      close(left, torch.tensor([[1.0, 1.0, 0.0, 1.0]])))

# mix
mix = Mix(4, 6)
check('a mix follows a global turn', follows(lambda f: Bundle(f.scalars, mix(f.vectors)), bundle))
check('a mix is linear', close(mix(2 * bundle.vectors + 1j * bundle.vectors), (2 + 1j) * mix(bundle.vectors)))
check('a mix of zero vectors is zero', bool((mix(torch.zeros(2, 4, dtype=torch.cfloat)) == 0).all()))
check('a mix has only real parameters', all(not p.is_complex() for p in mix.parameters()))

# gate
gate = Gate(5, 6)
check('a gate is complex, one for each channel',
      gate(bundle.scalars).shape == (batch, 6) and gate(bundle.scalars).is_complex())
check('a gate starts near 1', bool((gate(bundle.scalars) - 1).abs().mean() < 0.5))
check('a gated mix follows a global turn',
      follows(lambda f: Bundle(f.scalars, gate(f.scalars) * mix(f.vectors)), bundle))

# the checks must be able to fail: three operations that break the rules
check('a conjugate is caught', not follows(lambda f: Bundle(f.scalars, f.vectors.conj()), bundle))
check('a constant added to a vector is caught', not follows(lambda f: Bundle(f.scalars, f.vectors + 1), bundle))
check('a scalar made from one part of a vector is caught',
      not follows(lambda f: Bundle(f.vectors.real, f.vectors), bundle))

# block
blocks = (('block', EquivariantBlock(5, 4, 8, 6, narrow_count=4)),
          ('block that narrows', EquivariantBlock(5, 4, 8, 6, narrow_count=2)))
for name, block in blocks:
    out = block(bundle)
    check(f'{name}: the expected numbers of scalars and vectors',
          out.scalars.shape == (batch, 8) and out.vectors.shape == (batch, 6))
    check(f'{name}: follows a global turn', follows(block, bundle))
    other = block(turn_one(bundle, 0, 1.0))
    check(f'{name}: notices a turn of one input vector',
          not close(other.scalars, out.scalars) and not close(other.vectors, out.vectors))
    double = block(Bundle(bundle.scalars, 2 * bundle.vectors))
    check(f'{name}: is not linear in the vectors', not close(double.vectors, 2 * out.vectors))
    still = block(Bundle(bundle.scalars, torch.zeros_like(bundle.vectors)))
    check(f'{name}: zero vectors in give zero vectors out, and finite scalars',
          bool((still.vectors == 0).all()) and bool(still.scalars.isfinite().all()))
    zero = Bundle(bundle.scalars, torch.zeros_like(bundle.vectors).requires_grad_())
    result = block(zero)
    (result.scalars.sum() + result.vectors.abs().sum()).backward()
    gradients = [zero.vectors.grad] + [p.grad for p in block.parameters()]
    check(f'{name}: gradients are finite at zero vectors',
          all(bool(g.isfinite().all()) for g in gradients if g is not None))
    check(f'{name}: only real parameters, so the fused optimiser applies',
          all(not p.is_complex() for p in block.parameters()))

# two blocks in a row, and pack
first, second = EquivariantBlock(5, 4, 8, 6, narrow_count=4), EquivariantBlock(8, 6, 8, 6, narrow_count=3)
check('two blocks in a row follow a global turn', follows(lambda f: second(first(f)), bundle))
packed = pack(first(bundle))
check('pack gives a fixed overall magnitude',
      close(join(packed).norm(dim=-1), torch.full((batch,), (8 + 2 * 6) ** 0.5)))
check('pack follows a global turn', follows(lambda f: pack(first(f)), bundle))

# pool
token_count = 7
tokens = Bundle(torch.randn(batch, token_count, 8), torch.randn(batch, token_count, 4, dtype=torch.cfloat))
hidden = torch.rand(batch, token_count) < 0.3
hidden[:, 0] = False # at least one token shown in every bag
pool = EquivariantPool(8, 4, heads=2)
pooled = pool(tokens, hidden)
check('pool: one bundle for each bag', pooled.scalars.shape == (batch, 8) and pooled.vectors.shape == (batch, 4))
check('pool: follows a global turn', follows(lambda b: pool(b, hidden), tokens))
leading = torch.arange(token_count) == 0 # the first token of each bag, which is always shown
other = pool(Bundle(tokens.scalars, tokens.vectors * torch.where(leading, 1j, 1)[:, None]), hidden)
check('pool: notices a turn of one token alone',
      not close(other.vectors, pooled.vectors) and not close(other.vectors, 1j * pooled.vectors))
noise = Bundle(torch.where(hidden[..., None], 9.0, tokens.scalars), torch.where(hidden[..., None], 9j, tokens.vectors))
check('pool: ignores what a hidden token holds', close(pool(noise, hidden).scalars, pooled.scalars)
      and close(pool(noise, hidden).vectors, pooled.vectors))
order = torch.randperm(token_count)
mixed = pool(Bundle(tokens.scalars[:, order], tokens.vectors[:, order]), hidden[:, order])
check('pool: ignores the order of the tokens',
      close(mixed.scalars, pooled.scalars) and close(mixed.vectors, pooled.vectors))
check('pool: only real parameters', all(not p.is_complex() for p in pool.parameters()))

# training
block = EquivariantBlock(5, 4, 8, 6, narrow_count=4)
try:
    optimizer = torch.optim.AdamW(block.parameters(), lr=1e-2, fused=True)
except RuntimeError: # an older PyTorch without a fused optimiser on this device
    optimizer = torch.optim.AdamW(block.parameters(), lr=1e-2)
target = bundle.vectors[:, :1] * bundle.scalars[:, :1] # a vector scaled by a scalar: not linear, but a gate can do it
losses = []
for _ in range(300):
    loss = (block(bundle).vectors[:, :1] - target).abs().square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
learned = losses[-1] < 0.05 * losses[0]
check(f'a block learns a scalar times a vector (loss {losses[0]:.3f} to {losses[-1]:.4f})', learned)
check('and still follows a global turn after training', follows(block, bundle))

print(f'\n{len(failures)} failed' if failures else '\nall passed')
