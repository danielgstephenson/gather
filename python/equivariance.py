# Operations that respect a global turn of all inputs.
#
# A scalar is a real number that a global turn leaves alone: a distance, a speed, a charge.
# A vector is a pair of real numbers that a global turn by theta turns by theta: an offset, a velocity.
# A pair is read as one complex number, its real part then its imaginary part, and a turn multiplies that
# number by exp(i * theta). The pairs are kept as reals, side by side in one tensor, so that the model can be compiled.
# Scalar outputs are invariant: a global turn of all the inputs does not change them.
# Vector outputs are equivariant: they turn along with a global turn of all the inputs.
#
# The rules that keep this true:
#   scalars and vectors are never added to each other
#   a vector times the conjugate of a vector gives two scalars, its real and imaginary parts
#   a scalar (or a complex valued function of scalars) times a vector gives a vector
#   vectors are only combined with complex weights and no bias, each weight being a pair of reals as well
#   anything may be done to scalars

import math
from typing import NamedTuple
import torch
from torch import Tensor, nn

class Bundle(NamedTuple): # scalars and vectors, side by side and never mixed
    scalars: Tensor # (..., scalar_count), real
    vectors: Tensor # (..., 2 * vector_count), real: the two parts of the first vector, then of the second, and so on

# The join function converts a bundle into one tensor: the scalars, then each vector's two parts.
def join(bundle: Bundle) -> Tensor:
    return torch.cat([bundle.scalars, bundle.vectors], dim=-1) # (..., scalar_count + 2 * vector_count)

def split(joined: Tensor, scalar_count: int) -> Bundle: # the reverse of join
    return Bundle(joined[..., :scalar_count], joined[..., scalar_count:])

def get_pairs(vectors: Tensor) -> tuple[Tensor, Tensor]: # the real parts and the imaginary parts, (..., count) each
    pairs = vectors.unflatten(-1, (-1, 2)) # (..., count, 2)
    return pairs[..., 0], pairs[..., 1]

def put_pairs(real: Tensor, imaginary: Tensor) -> Tensor: # the reverse of get_pairs, (..., 2 * count)
    return torch.stack([real, imaginary], dim=-1).flatten(start_dim=-2)

# The times function multiplies vectors as complex numbers, one by one. Either may hold a single vector for all.
# A turn of either input turns the output: this is how a gate scales and swings a vector.
def times(first: Tensor, second: Tensor) -> Tensor:
    (a, b), (c, d) = get_pairs(first), get_pairs(second)
    return put_pairs(a * c - b * d, a * d + b * c)

def add(first: Bundle, second: Bundle) -> Bundle: # scalars with scalars and vectors with vectors
    return Bundle(first.scalars + second.scalars, first.vectors + second.vectors)

def concat(bundles: list[Bundle], dim: int) -> Bundle: # scalars beside scalars and vectors beside vectors
    return Bundle(torch.cat([b.scalars for b in bundles], dim=dim), torch.cat([b.vectors for b in bundles], dim=dim))

def turn(bundle: Bundle, angle: float) -> Bundle: # the same bundle after a global turn by the angle
    factor = torch.tensor([math.cos(angle), math.sin(angle)]) # exp(i * angle), as a pair
    return Bundle(bundle.scalars, times(bundle.vectors, factor))

# Input: equivariant (..., 2 * vector_count)
# Output: invariant (..., vector_count ** 2)
def get_invariants(vectors: Tensor) -> Tensor:
    real, imaginary = get_pairs(vectors) # (..., count) each
    count = real.shape[-1]
    row, column = torch.triu_indices(count, count, offset=1) # each pair of different vectors, taken once
    square = real ** 2 + imaginary ** 2 # (..., count), the squared magnitude of each vector
    # one vector times the conjugate of another: how the first sits against the second
    along = real[..., row] * real[..., column] + imaginary[..., row] * imaginary[..., column] # (..., pairs)
    across = imaginary[..., row] * real[..., column] - real[..., row] * imaginary[..., column] # (..., pairs)
    return torch.cat([square, along, across], dim=-1) # all that a global turn cannot change

def pack(bundle: Bundle) -> Bundle: # the same bundle at a fixed overall magnitude
    joined = join(bundle)
    magnitude = joined.norm(dim=-1, keepdim=True).clamp(min=1e-6) # (..., 1), a scalar
    scale = joined.shape[-1] ** 0.5 / magnitude
    return Bundle(bundle.scalars * scale, bundle.vectors * scale)

class Mix(nn.Module): # a linear map on vectors with complex weights and no bias
    def __init__(self, count_in: int, count_out: int):
        super().__init__()
        scale = (2 * count_in) ** -0.5 # so an output's magnitude is about that of an input
        self.weight = nn.Parameter(scale * torch.randn(count_out, count_in, 2)) # pairs of reals, read as complex
    # get_matrix gives one real matrix that does the work of the complex weights: (2 * count_in, 2 * count_out).
    # A complex weight a + bi takes the pair (x, y) to (a * x - b * y, b * x + a * y).
    def get_matrix(self) -> Tensor:
        a, b = self.weight[..., 0].T, self.weight[..., 1].T # (count_in, count_out) each
        from_real = torch.stack([a, b], dim=-1) # (count_in, count_out, 2), what an input's real part gives
        from_imaginary = torch.stack([-b, a], dim=-1) # what its imaginary part gives
        return torch.stack([from_real, from_imaginary], dim=1).flatten(start_dim=2).flatten(end_dim=1)
    def forward(self, vectors: Tensor) -> Tensor: # (..., 2 * count_in) in, (..., 2 * count_out) out
        return vectors @ self.get_matrix()
    def __call__(self, vectors: Tensor) -> Tensor: # gives a call the types of forward
        return super().__call__(vectors)

class Gate(nn.Module): # returns one complex number, as a pair, for each vector channel
    def __init__(self, scalar_count: int, vector_count: int):
        super().__init__()
        self.linear = nn.Linear(scalar_count, 2 * vector_count) # a real and an imaginary part for each channel
        with torch.no_grad(): # start near 1, so a vector passes through until training says otherwise
            self.linear.weight.mul_(0.1)
            self.linear.bias.copy_(torch.tensor([1.0, 0.0]).repeat(vector_count))
    def forward(self, scalars: Tensor) -> Tensor: # (..., scalar_count) in, (..., 2 * vector_count) out
        return self.linear(scalars)
    def __call__(self, scalars: Tensor) -> Tensor: # gives a call the types of forward
        return super().__call__(scalars)

class EquivariantBlock(nn.Module): # scalars and vectors in, scalars and vectors out
    def __init__(self, scalars_in: int, vectors_in: int, scalars_out: int, vectors_out: int, narrow_count: int):
        super().__init__()
        self.narrow = Mix(vectors_in, narrow_count) # the vectors that are compared in pairs
        self.net = nn.Sequential( # an ordinary network: scalars and invariants in, scalars out
            nn.Linear(scalars_in + narrow_count ** 2, scalars_out), nn.SiLU(), nn.Linear(scalars_out, scalars_out))
        self.mix_in = Mix(vectors_in, vectors_out) # fixed blends of the input vectors
        self.gate = Gate(scalars_out, vectors_out) # how far to scale and swing each blend, given the situation
        self.mix_out = Mix(vectors_out, vectors_out) # blends of the gated blends
    def forward(self, bundle: Bundle) -> Bundle:
        compared = self.narrow(bundle.vectors) # (..., 2 * narrow_count)
        invariants = get_invariants(compared) # (..., narrow_count ** 2)
        scalars = self.net(torch.cat([bundle.scalars, invariants], dim=-1)) # (..., scalars_out)
        vectors = self.mix_out(times(self.gate(scalars), self.mix_in(bundle.vectors))) # (..., 2 * vectors_out)
        return Bundle(scalars, vectors)
    def __call__(self, bundle: Bundle) -> Bundle: # gives a call the types of forward
        return super().__call__(bundle)

class EquivariantPool(nn.Module): # one bundle for each bag of tokens: attention with fixed learned queries
    def __init__(self, scalar_count: int, vector_count: int, heads: int):
        super().__init__()
        self.heads = heads
        self.score = nn.Linear(scalar_count, heads) # an attention score for each head, from the scalars alone
        self.scalar_value = nn.Linear(scalar_count, scalar_count) # what a token's scalars contribute when it is chosen
        self.vector_value = Mix(vector_count, vector_count) # the same for its vectors
        self.scalar_out = nn.Linear(scalar_count, scalar_count) # mixes the heads' answers
        self.vector_out = Mix(vector_count, vector_count)
    # Inputs: 
    #   bundle: a bundle of (batch, token_count, scalar_count) and (batch, token_count, 2 * vector_count)
    #   hidden: (batch, token_count), true for a token to leave out
    # Output: a bundle of (batch, scalar_count) and (batch, 2 * vector_count)
    def forward(self, bundle: Bundle, hidden: Tensor) -> Bundle:
        scores = self.score(bundle.scalars) # (batch, token_count, heads)
        scores = scores.masked_fill(hidden[:, :, None], float('-inf')) # hidden tokens get no weight
        weights = scores.softmax(dim=1) # (batch, token_count, heads), summing to 1 over the tokens
        per_head = (self.heads, -1) # each head pools its own share of the scalars and vectors
        scalars = self.scalar_value(bundle.scalars).unflatten(-1, per_head) # (batch, token_count, heads, scalar_count // heads)
        vectors = self.vector_value(bundle.vectors).unflatten(-1, per_head) # (batch, token_count, heads, 2 * vector_count // heads)
        scalars = (weights[..., None] * scalars).sum(dim=1).flatten(start_dim=1) # (batch, scalar_count)
        vectors = (weights[..., None] * vectors).sum(dim=1).flatten(start_dim=1) # (batch, 2 * vector_count), real weights
        return Bundle(self.scalar_out(scalars), self.vector_out(vectors))
    def __call__(self, bundle: Bundle, hidden: Tensor) -> Bundle: # gives a call the types of forward
        return super().__call__(bundle, hidden)
