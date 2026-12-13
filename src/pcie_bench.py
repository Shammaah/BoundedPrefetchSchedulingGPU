"""Step 2: H2D bandwidth/latency curve (pinned vs pageable, idle vs while computing).  Output: JSON for the planner."""
import argparse, json, subprocess
import numpy as np, torch

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
sizes_mb = [1, 4, 16, 64, 256, 512, 1024]
comp = torch.cuda.Stream(); copy = torch.cuda.Stream()
import os
DT = {"bf16": torch.bfloat16, "fp16": torch.float16}[os.environ.get("P23_DTYPE", "bf16")]   # same precision as runs
A = torch.randn(8192, 8192, device="cuda", dtype=DT)

def h2d(mb, pinned, busy, reps=10):
    src = torch.empty(int(mb * 2**20), dtype=torch.uint8, pin_memory=pinned)
    dst = torch.empty_like(src, device="cuda")
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        if busy:
            with torch.cuda.stream(comp):
                for _ in range(20): A @ A
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        with torch.cuda.stream(copy):
            s.record(); dst.copy_(src, non_blocking=pinned); e.record()
        torch.cuda.synchronize(); ts.append(s.elapsed_time(e) / 1e3)
    return float(np.median(ts))

res = {"gpu": torch.cuda.get_device_name(0)}
try:
    res["pcie"] = subprocess.run(["nvidia-smi", "--query-gpu=pcie.link.gen.current,pcie.link.width.current",
                                  "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
except Exception: pass
for pinned in (True, False):
    for busy in (False, True):
        key = f"{'pinned' if pinned else 'pageable'}_{'busy' if busy else 'idle'}"
        t = [h2d(mb, pinned, busy) for mb in sizes_mb]
        b = np.array(sizes_mb) * 2**20
        slope, icpt = np.polyfit(b, t, 1)          # t = latency + bytes / bw
        res[key] = {"sizes_mb": sizes_mb, "sec": t, "bw_GBps": 1 / slope / 2**30, "lat_ms": max(icpt, 0) * 1e3}
        print(key, f"{res[key]['bw_GBps']:.1f} GB/s, {res[key]['lat_ms']:.3f} ms")
json.dump(res, open(a.out, "w"), indent=1)
