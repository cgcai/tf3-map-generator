"""Constants shared by all stages."""
import time

PX_FINE = 4.0      # metres per pixel in TF3
UPSAMPLE = 4       # coarse grid = 16 m/px


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {msg}", flush=True)
