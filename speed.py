# Times a fixed piece of plain arithmetic and prints the date, the time of day and the seconds it took.
# The same loop took 0.18 s on this VPS at midday on 23 December, so the figure shows how fast the machine is running.
import datetime, time
start = time.perf_counter()
total = 0
for k in range(5000000): total += k
print(datetime.datetime.now().isoformat(sep=' ', timespec='seconds'), round(time.perf_counter() - start, 2))
