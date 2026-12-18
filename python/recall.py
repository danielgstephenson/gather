# Recalling memories: attention over a bag of them, in a way that respects a global turn.

from math import log
from typing import NamedTuple
import torch
from torch import nn, Tensor
from memory2 import Bag
from equivariance import Bundle, Gate, Mix
from config import *

# A key is a bundle, and so is a query. A memory's score is the inner product of its key with the query.
# A key's scalars are waves over the time since the memory, made from the memory's scalars, then bumps over distance.
# A key's vectors are made from the memory's vectors and from the offset to where it was made.
harmonic_count = window_width // 2 # waves that turn with time: the ones that fit a full bag
constant_count = 10 # frequency zero waves that do not turn with time, for matching on what a memory holds at any age
pair_count = harmonic_count + constant_count # each wave is a pair of numbers, read as one complex number
wave_size = 2 * pair_count # the numbers that make up a key's waves
bump_count = 8 # smooth bumps over distance, for matching on how far away a memory was made
key_scalar_count = wave_size + bump_count # scalars of a query or key
key_vector_count = 8 # vectors of a query or key, matched by magnitude and relative direction
bump_scale = 25.0 # this sets the finest spacing between bumps
bump_limit = log(1 + 2 * world_radius_max / bump_scale) # the log distance across the largest world
bump_step = bump_limit / (bump_count - 1) # in log distance: the gap between bumps, and the spread of each
bump_centers = torch.arange(bump_count) * bump_step # (bump_count,), in log distance
harmonics = 2 * torch.pi * torch.arange(1, harmonic_count + 1) / window_width # (harmonic_count,), radians per slot
frequencies = torch.cat([harmonics, torch.zeros(constant_count)]) # (pair_count,), a frequency for every pair

# Input: a distance in world units, (..., 1)
# Output: the height of each bump at that distance, (..., bump_count), each between 0 and 1
def get_bumps(distance: Tensor) -> Tensor:
    log_distance = torch.log1p(distance / bump_scale) # ln(1 + distance / bump_scale): even steps here grow with distance
    return torch.exp(-0.5 * ((log_distance - bump_centers) / bump_step) ** 2)

class Gap(NamedTuple): # what lies between the present and each memory, in place and in time
    offset: Tensor # (batch, width), complex, to where each memory was made, in view radii
    direction: Tensor # (batch, width), the direction of the offset, a unit complex number or zero
    bumps: Tensor # (batch, width, bump_count), encodes how far away each memory was made
    slots: Tensor # (batch, width, 1), the time since each memory, measured in memory slots

class Recall(nn.Module): # attention over a bag of memories
    def __init__(self, scalar_count: int, vector_count: int, heads: int, stride: int): # stride: steps between memories
        super().__init__()
        self.heads, self.stride = heads, stride
        scale = wave_size ** -0.5
        self.query_base_scalars = nn.Parameter(scale * torch.randn(heads, key_scalar_count)) # query baseline scalars
        self.query_present_scalars = nn.Linear(scalar_count, heads * key_scalar_count) # what the present's scalars add
        self.query_vectors = Mix(vector_count, heads * key_vector_count) # a query's vectors, from the present's vectors
        self.key_waves = nn.Linear(scalar_count, wave_size) # a key's waves, from the memory's scalars
        self.key_vectors = Mix(vector_count, key_vector_count) # a key's vectors, from the memory's vectors
        self.offset_weight = Gate(bump_count, key_vector_count) # how the direction to a memory enters a key's vectors
        self.blank = nn.Parameter(scale * torch.randn(wave_size)) # the waves of the key of "no memory"
        self.out_scalars = nn.Linear(heads * (scalar_count + 1), scalar_count) # reads each head's pooled scalars, age
        self.out_vectors = Mix(heads * (vector_count + 1), vector_count) # reads each head's pooled vectors and offset
        for layer in (self.query_present_scalars, self.out_scalars): # the present has no say in the query yet; the result is zero
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        for mix in (self.query_vectors, self.out_vectors): # a query has no vectors of its own, so that part starts silent
            nn.init.zeros_(mix.weight)
    # get_query gives what each head asks for.
    # Output: a bundle of (batch, heads, key_scalar_count) and (batch, heads, key_vector_count)
    def get_query(self, present: Bundle) -> Bundle:
        batch = present.scalars.shape[0]
        scalars = self.query_base_scalars + self.query_present_scalars(present.scalars).view(batch, self.heads, -1)
        vectors = self.query_vectors(present.vectors).view(batch, self.heads, -1)
        return Bundle(scalars, vectors)
    # get_gap gives what lies between the present and each memory.
    # Position (batch, 2) and time (batch, 1) are the present's and are absolute; only differences enter.
    def get_gap(self, memories: Bag, position: Tensor, time: Tensor) -> Gap:
        offset = memories.position - position[:, None, :] # (batch, width, 2), to where each memory was made, a vector
        distance = offset.norm(dim=-1, keepdim=True) # (batch, width, 1), a scalar
        offset = torch.complex(offset[..., 0], offset[..., 1]) / view_radius # (batch, width), complex
        direction = offset / offset.abs().clamp(min=1e-6) # (batch, width), a unit complex number, or zero
        slots = (time[:, None, :] - memories.time) / (self.stride * time_step) # (batch, width, 1), memories ago
        return Gap(offset, direction, get_bumps(distance), slots)
    # get_keys gives what each memory is matched by.
    # Inputs: each memory's summary, (batch, width, scalar_count) and (batch, width, vector_count), and its gap
    # Output: a bundle of (batch, width, key_scalar_count) and (batch, width, key_vector_count)
    def get_keys(self, summaries: Bundle, gap: Gap) -> Bundle:
        waves = self.key_waves(summaries.scalars).unflatten(-1, (pair_count, 2)) # (batch, width, pair_count, 2)
        waves = torch.complex(waves[..., 0], waves[..., 1]) # each pair read as one complex number
        angle = gap.slots * frequencies # (batch, width, pair_count), each wave's angle since the memory
        waves = waves * torch.polar(torch.ones_like(angle), angle) # turned by time; a constant wave does not turn
        waves = torch.view_as_real(waves).flatten(start_dim=-2) # (batch, width, wave_size)
        toward = gap.direction[..., None] * self.offset_weight(gap.bumps) # (batch, width, key_vector_count)
        return Bundle(torch.cat([waves, gap.bumps], dim=-1), self.key_vectors(summaries.vectors) + toward)
    # get_weights gives how much each head draws on each memory.
    # Inputs: the query (batch, heads, ...), the keys (batch, width, ...), and hidden (batch, width)
    # Output: (batch, heads, width), summing to less than 1 over the memories, the rest going to "no memory"
    def get_weights(self, query: Bundle, keys: Bundle, hidden: Tensor) -> Tensor:
        width = hidden.shape[1]
        scores = keys.scalars @ query.scalars.transpose(1, 2) # (batch, width, heads), the inner product: the scalars
        scores = scores + (keys.vectors.conj() @ query.vectors.transpose(1, 2)).real # and the vectors; turns cancel
        scores = scores.masked_fill(hidden[:, :, None], float('-inf')) # hidden memories get no weight
        blank = (query.scalars[..., :wave_size] @ self.blank)[:, None, :] # (batch, 1, heads), "no memory" is waves only
        weights = (torch.cat([scores, blank], dim=1) / wave_size ** 0.5).softmax(dim=1)[:, :width]
        return weights.transpose(1, 2)
    # pool gives each head's weighted sum of what the memories hold, with their ages and offsets, read into one bundle.
    # Output: a bundle of (batch, scalar_count) and (batch, vector_count)
    def pool(self, summaries: Bundle, gap: Gap, weights: Tensor) -> Bundle:
        age = gap.slots / weights.shape[-1] # (batch, width, 1), 1 after a full bag
        scalars = weights @ torch.cat([summaries.scalars, age], dim=-1) # (batch, heads, scalar_count + 1)
        vectors = torch.cat([summaries.vectors, gap.offset[..., None]], dim=-1) # (batch, width, vector_count + 1)
        vectors = weights.to(vectors.dtype) @ vectors # (batch, heads, vector_count + 1), with real weights
        return Bundle(self.out_scalars(scalars.flatten(start_dim=1)), self.out_vectors(vectors.flatten(start_dim=1)))
    # Inputs:
    #   present: the present summary, from which the query is made: (batch, scalar_count) and (batch, vector_count)
    #   memories: a bag of memories, each a past summary tagged with where and when it was made, (batch, width, ...)
    #   position: (batch, 2), where the bot is at present. It is absolute, but only differences are used.
    #   time: (batch, 1), the present time. Only differences are used.
    # Output: a bundle of (batch, scalar_count) and (batch, vector_count)
    def forward(self, present: Bundle, memories: Bag, position: Tensor, time: Tensor) -> Bundle:
        summaries = Bundle(memories.scalars, memories.vectors) # what each memory holds, without its tags
        gap = self.get_gap(memories, position, time) # where and when each memory was made, relative to the present
        query = self.get_query(present) # what each head asks for
        keys = self.get_keys(summaries, gap) # what each memory is matched by
        weights = self.get_weights(query, keys, memories.hidden) # how much each head draws on each memory
        return self.pool(summaries, gap, weights)
    # __call__ gives a call the types of forward
    def __call__(self, present: Bundle, memories: Bag, position: Tensor, time: Tensor) -> Bundle:
        return super().__call__(present, memories, position, time)
