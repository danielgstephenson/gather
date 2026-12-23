import time, torch
torch.set_num_threads(1)
a = torch.randn(30, 2); c = torch.randn(30, 16, dtype=torch.complex64); w = torch.randn(32, 32); x = torch.randn(30, 32)
i = torch.randint(0, 30, (30,))
def clock(f, n=100000):
    t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1e6
t = time.perf_counter(); s = 0
for k in range(5000000): s += k
print(f'python loop      {time.perf_counter() - t:.2f} s')
print(f'add              {clock(lambda: a + a):.1f} us')
print(f'complex multiply {clock(lambda: c * c):.1f} us')
print(f'matrix product   {clock(lambda: x @ w):.1f} us')
print(f'index            {clock(lambda: a[i]):.1f} us')
print(f'norm             {clock(lambda: a.norm(dim=-1)):.1f} us')
