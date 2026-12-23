# Times the same small piece of plain Python on each logical processor in turn, to show which are fast and which
# are slow, and where Windows puts the work when it is left to choose. It takes about twenty seconds, needs nothing
# from the project and writes nothing to disk.

import os, sys, time

def pin(processor: int | None): # run this thread on one logical processor, or on any if None
    count = os.cpu_count() or 1
    if sys.platform == 'win32':
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentThread.restype = ctypes.c_void_p
        kernel.SetThreadAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        kernel.SetThreadAffinityMask.restype = ctypes.c_size_t
        mask = (1 << count) - 1 if processor is None else 1 << processor
        if kernel.SetThreadAffinityMask(kernel.GetCurrentThread(), mask) == 0:
            raise OSError(f'could not move to processor {processor}')
    else:
        os.sched_setaffinity(0, range(count) if processor is None else {processor})
    time.sleep(0.01) # give the move a moment to happen

def work() -> float: # seconds for a fixed loop, the best of three after a warm-up
    def loop(n: int) -> float:
        start = time.perf_counter()
        total = 0
        for k in range(n):
            total += k
        return time.perf_counter() - start
    loop(3000000) # the warm-up, so the clock has a chance to rise
    return min(loop(3000000) for _ in range(3))

count = os.cpu_count() or 1
pin(None)
free = [work() for _ in range(3)]
times = []
for processor in range(count):
    pin(processor)
    times.append(work())
pin(None)
free += [work() for _ in range(3)]

best = min(times)
print('seconds for three million steps of a plain loop, on each logical processor')
for processor, seconds in enumerate(times):
    bar = '#' * round(20 * best / seconds)
    print(f'  processor {processor:2d}  {seconds:.3f} s  {seconds / best:4.1f} times the fastest  {bar}')
low, high = min(free), max(free)
print(f'left to the system: {low:.3f} to {high:.3f} s, {low / best:.1f} to {high / best:.1f} times the fastest')
