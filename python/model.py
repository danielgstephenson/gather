import os
from typing import Any
import torch
from torch import nn, Tensor
from observe import Archive
from remember import Memory
from config import action_tensor, observer_size, star_token_size, boundary_token_size, \
    view_radius, time_step, memory_stride, summary_width

own_size = 10 # 3 squared lengths, 3 dot products, 3 cross products, score
own_index = torch.tensor([0, 8, 16, 2, 3, 4, 5, 10, 11]) # 3 squared lengths, then a dot and a cross for each pair
quarter_turn = torch.tensor([1.0, -1.0]) # after swapping a vector's coordinates, this turns it a quarter turn

def dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(dim=-1, keepdim=True)

def cross(a: Tensor, b: Tensor) -> Tensor: 
    return a[..., :1] * b[..., 1:] - a[..., 1:] * b[..., :1]

def get_relation_size(vector_count: int) -> int: # the size of what get_relation returns
    return 8 * vector_count + vector_count * (vector_count - 1) # 8 for each vector, 2 for each pair of them

def get_references(vectors: tuple[Tensor, ...]) -> Tensor: # the observer's vectors, each followed by its quarter turn
    stacked = torch.stack(vectors, dim=1) # (batch, vector_count, 2)
    turned = stacked.flip(-1) * quarter_turn # a dot product with a turned vector is a cross product with the original
    return torch.stack([stacked, turned], dim=2).flatten(1, 2) # (batch, 2 * vector_count, 2)

def get_products(vectors: Tensor, reference_vectors: Tensor) -> Tensor: # a dot and a cross product with each reference vector
    return (vectors[..., None, :] * reference_vectors[:, None, :, :]).sum(dim=-1) # (batch, token_count, 2 * vector_count)

def get_relation(orb_vectors: list[Tensor], reference_vectors: Tensor) -> Tensor: # how a token's vectors lie
    features = []
    for part in orb_vectors: # each (batch, token_count, 2), one of the token's own vectors
        features += [part.norm(dim=-1, keepdim=True), dot(part, part), get_products(part, reference_vectors)]
    for i in range(len(orb_vectors)):
        for j in range(i + 1, len(orb_vectors)):
            features += [dot(orb_vectors[i], orb_vectors[j]), cross(orb_vectors[i], orb_vectors[j])]
    return torch.cat(features, dim=-1) # (batch, token_count, relation_size)

class Pool(nn.Module): # one vector for each bag of tokens: attention with a single learned query
    def __init__(self, embed_size: int, heads: int):
        super().__init__()
        self.heads = heads
        head_size = embed_size // heads
        self.query = nn.Parameter(torch.randn(heads, head_size) / head_size ** 0.5) # (heads, head_size)
        self.key = nn.Linear(embed_size, embed_size) # what each token is matched against the question by
        self.value = nn.Linear(embed_size, embed_size) # what each token contributes when it is chosen
        self.out = nn.Linear(embed_size, embed_size) # mixes the heads' answers into one vector
    def forward(self, vectors: Tensor, hidden: Tensor) -> Tensor: # vectors (batch,token_count,embed_size), hidden (batch,token_count)
        keys = self.key(vectors).unflatten(-1, (self.heads, -1)) # (batch, token_count, heads, head_size)
        values = self.value(vectors).unflatten(-1, (self.heads, -1)) # (batch, token_count, heads, head_size)
        scores = (keys * self.query).sum(dim=-1) / keys.shape[-1] ** 0.5 # (batch, token_count, heads)
        scores = scores.masked_fill(hidden[:, :, None], float('-inf')) # hidden tokens get no weight
        weights = scores.softmax(dim=1) # (batch, token_count, heads), summing to 1 over the tokens
        pooled = (weights[..., None] * values).sum(dim=1).flatten(start_dim=1) # (batch, embed_size)
        return self.out(pooled) # (batch, embed_size)

class Bot(nn.Module):
    def __init__(self, embed_size: int = 64, heads: int = 4):
        super().__init__()
        star_size = star_token_size - 1 # the seen flag is a mask, not a feature
        boundary_size = boundary_token_size - 1 # the same for the boundary
        self.observer_embed = nn.Sequential(
            nn.Linear(observer_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size))
        self.star_embed = nn.Sequential(
            nn.Linear(star_size + observer_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size))
        self.boundary_embed = nn.Sequential(
            nn.Linear(boundary_size + observer_size, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size))
        self.pool1 = Pool(embed_size, heads) # the tokens of one view into a summary
        self.embed1 = nn.Sequential(nn.Linear(embed_size + 3, embed_size), nn.SiLU(), nn.Linear(embed_size, embed_size))
        self.pool2 = Pool(embed_size, heads) # pool a bag of embed1
        self.value_head = nn.Sequential( # takes summary1, then summary2
            nn.Linear(2 * embed_size, embed_size), nn.SiLU(),
            nn.Linear(embed_size, embed_size), nn.SiLU(),
            nn.Linear(embed_size, 1))
    def embed(self, net: nn.Module, tokens: Tensor, observer: Tensor) -> tuple[Tensor, Tensor]:
        context = observer[:, None, :].expand(-1, tokens.shape[1], -1) # (batch, token_count, observer_size)
        features = torch.cat([tokens[..., :-1], context], dim=-1) # everything but the seen flag, then the observer
        hidden = tokens[..., -1] < 0.5 # (batch, token_count), the seen flag says which rows are hidden
        return net(features), hidden # (batch, token_count, embed_size), (batch, token_count)
    def encode1(self, archive: Archive) -> Tensor: # one summary for each observation
        observer = archive.observer.flatten(end_dim=-2) # (batch, observer_size)
        boundary = archive.boundary.flatten(end_dim=-3) # (batch, 1, 3)
        stars = archive.stars.flatten(end_dim=-3) # (batch, star_view_count, 4)
        batch = observer.shape[0]
        boundary_tokens, boundary_hidden = self.embed(self.boundary_embed, boundary, observer)
        star_tokens, star_hidden = self.embed(self.star_embed, stars, observer)
        observer_token = self.observer_embed(observer)[:, None, :] # (batch, 1, embed_size)
        tokens = torch.cat([observer_token, boundary_tokens, star_tokens], dim=1) # (batch, tokens, embed_size)
        shown = torch.zeros(batch, 1, dtype=torch.bool) # the observer token is never hidden
        hidden = torch.cat([shown, boundary_hidden, star_hidden], dim=1) # (batch, token_count)
        return self.pool1(tokens, hidden) # (batch, embed_size)
    def encode2(self, memory: Memory, position: Tensor, time: Tensor) -> Tensor: # one summary for each bag of memories
        displacement = (memory.position - position[:, None, :]) / view_radius # (batch, summary_width, 2)
        age = (time[:, None, :] - memory.time) / (summary_width * memory_stride * time_step) 
        tokens = torch.cat([memory.summary, displacement, age], dim=-1) # (batch, summary_width, embed_size + 3)
        blank = torch.zeros_like(tokens[:, :1]) # (batch, 1, embed_size + 3), stands for "no memory" and is never hidden
        tokens = torch.cat([tokens, blank], dim=1) # (batch, summary_width + 1, embed_size + 3)
        hidden = torch.cat([memory.hidden, torch.zeros_like(memory.hidden[:, :1])], dim=1) # (batch, summary_width + 1)
        summary = self.embed1(tokens) # (batch, summary_width + 1, embed_size)
        return self.pool2(summary, hidden) # (batch, embed_size)
    def recall2(self, archive: Archive, bag1: Memory) -> Tensor: # the bag of each observer, as read from here and now
        position = archive.position.flatten(end_dim=-2) # (batch, 2)
        time = archive.time.flatten(end_dim=-2) # (batch, 1)
        return self.encode2(bag1, position, time) # (batch, embed_size)
    def judge(self, summary1: Tensor, summary2: Tensor) -> Tensor: # one value for each observation
        return self.value_head(torch.cat([summary1, summary2], dim=-1)).squeeze(-1) # (batch,)
    def value(self, archive: Archive, bag1: Memory) -> Tensor: # any leading shape in, the same leading shape out
        lead = archive.observer.shape[:-1] # (worlds, agents) when acting, (samples,) when training
        summary1 = self.encode1(archive) # (batch, embed_size)
        summary2 = self.recall2(archive, bag1) # (batch, embed_size)
        return self.judge(summary1, summary2).reshape(lead)
    def think(self, archive: Archive, bag1: Memory) -> tuple[Tensor, Tensor, Tensor]:
        with torch.no_grad():
            summary2 = self.recall2(archive, bag1) # (worlds * agents, embed_size), no part of it depends on velocity
        with torch.enable_grad():
            velocity = archive.observer[..., :2].detach().requires_grad_(True) # (worlds, agents, 2)
            observer = torch.cat([velocity, archive.observer[..., 2:]], dim=-1) # (worlds, agents, observer_size)
            summary1 = self.encode1(archive._replace(observer=observer)) # (worlds * agents, embed_size)
            value = self.judge(summary1, summary2).reshape(velocity.shape[:-1]) # (worlds, agents)
            gradient = torch.autograd.grad(value.sum(), velocity)[0] # (worlds, agents, 2)
        scores = gradient @ action_tensor.T # (worlds, agents, 9), how much each thrust raises the value
        return scores.argmax(dim=-1), value.detach(), summary1.detach()

checkpoint_dir = os.path.join(os.path.dirname(__file__), 'checkpoints')
checkpoint_stem = os.path.join(checkpoint_dir, 'checkpoint')
checkpoint_path = checkpoint_stem + '.pt'
os.makedirs(checkpoint_dir, exist_ok=True)

def load_checkpoint(model: Bot, device: torch.device) -> dict[str, Any] | None:
    if not os.path.exists(checkpoint_path):
        return None
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=device)
    model.load_state_dict(checkpoint['model'])
    return checkpoint