"""Run a command; sample CPU/RAM every 2 s; kill it if free RAM stays below a floor.

usage: python ram_watchdog.py <log.csv> <min_avail_mb> -- <command...>
"""
import subprocess, sys, time, csv
import psutil

log_path, floor = sys.argv[1], float(sys.argv[2])
cmd = sys.argv[sys.argv.index("--") + 1:]
child = subprocess.Popen(cmd)
proc = psutil.Process(child.pid)
low, t0, peak_rss = 0, time.time(), 0.0
with open(log_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t_s", "avail_mb", "swap_used_mb", "sys_cpu_pct", "child_rss_mb"])
    while child.poll() is None:
        try:
            rss = sum(p.memory_info().rss for p in [proc] + proc.children(recursive=True)) / 2**20
        except psutil.Error:
            rss = 0.0
        peak_rss = max(peak_rss, rss)
        avail = psutil.virtual_memory().available / 2**20
        w.writerow([round(time.time() - t0, 1), round(avail), round(psutil.swap_memory().used / 2**20),
                    psutil.cpu_percent(None), round(rss)])
        f.flush()
        low = low + 1 if avail < floor else 0
        if low >= 3:
            print(f"WATCHDOG: available RAM {avail:.0f} MB < {floor:.0f} MB for 3 samples; terminating",
                  flush=True)
            for p in proc.children(recursive=True) + [proc]:
                try: p.terminate()
                except psutil.Error: pass
            child.wait(30)
            print("WATCHDOG_STOPPED", flush=True)
            sys.exit(3)
        time.sleep(2)
print(f"WATCHDOG: child exit {child.returncode}; peak RSS {peak_rss:.0f} MB; elapsed {time.time()-t0:.0f}s",
      flush=True)
sys.exit(child.returncode)
