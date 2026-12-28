"""Time one solution on made-up cases of roughly official size.  python3 v2test/bench.py LABEL PATH"""
import os, statistics, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from eval import load_solution_module
from spec import CaseSpec, check_accuracy, generate_inputs
label, path = sys.argv[1:]
solve = load_solution_module(Path(path).resolve()).solve
cases = [CaseSpec("attention", 10240, 64, 512, 512, 20, 0.05, 1),
         CaseSpec("diffusion", 1024, 64, 2048, 2048, 160, 0.05, 2),
         CaseSpec("hotspot", 8192, 64, 1024, 1024, 160, 0.05, 3, collision_mode="hotspot")]
rows = []
for t in range(-2, 5):
    row = []
    for c in cases:
        x = generate_inputs(c, 100 + t)
        t0 = time.perf_counter()
        r = solve(*x)
        row.append((time.perf_counter() - t0) * 1000)
        if t == 0:
            f = Path(os.environ["LF"]) / f"want_{c.name}.npz"
            if label == "old":
                np.savez(f, *r)
            else:
                w = np.load(f)
                print("  same answer as old,", c.name, check_accuracy(*r, w["arr_0"], w["arr_1"])[:2])
    if t >= 0:
        rows.append(row)
med = [statistics.median(v) for v in zip(*rows)]
print(label, *(f"{c.name}={m:.2f}" for c, m in zip(cases, med)),
      f"TOTAL={statistics.median(map(sum, rows)):.2f} ms", flush=True)
