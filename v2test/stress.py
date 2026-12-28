"""Random shapes that go through the overlapped pipeline, checked against a NumPy FP64 reference."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "v2test")
from eval import load_solution_module
sys.argv, limit = ["fuzz.py", "none"], float(sys.argv[2])
code = Path("v2test/fuzz.py").read_text().split('if sys.argv[1] == "make"')[0]
exec(code)
sol = load_solution_module(Path("submissions/Noky-workplace/solution.py").resolve())
r = np.random.default_rng(int(time.time())); worst = n = bad = 0; end = time.time() + limit
while time.time() < end:
    steps, band = int(r.integers(1, 42)), int(r.choice([24, 40, 97, 144, 288, 432]))
    H = 2 * steps + 64 + band + int(r.integers(1, 700)); W = int(r.integers(65536 // H + 1, 65536 // H + 700))
    N, D = int(r.choice([1, 40, 700, 5000])), int(r.choice([1, 5, 33, 64])); hot = r.random() < 0.3
    c = np.stack([r.integers(0, 3 if hot else H, N), r.integers(0, 3 if hot else W, N)], 1).astype(np.int64)
    if hot: c[:, 0] = (c[:, 0] - 1) % H
    P, M = r.normal(0, r.choice([0.3, 1, 4]), (N, D)), r.normal(0, 0.5, (D, D))
    g = r.uniform(-1, 1, (H, W)) * r.choice([0.5, 1.5, 1.9999999, 3, 500]); dt = float(r.choice([0, 0.05, 0.25]))
    cfg = (int(r.choice([8, 26, 28, 46, 48, 58, 66, 68])), int(r.choice([256, 1024, 4096])), 0, int(r.integers(-1, 4)), int(r.integers(0, 5)), 1, band)
    sol._lib.lf_tune(*cfg)
    e = err(sol.solve(P, M, g, c, steps, dt), ref(P, M, g, c, steps, dt)); worst = max(worst, e); n += 1
    if not e <= 1: bad += 1; print("  WRONG", (N, D, H, W, steps, dt), cfg, e)
print(f"pipeline: {bad} wrong of {n} random shapes, worst error is {worst:.1e} of the tolerance", flush=True)
