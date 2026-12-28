"""Three made-up cases of roughly official size, timed and checked against a separate NumPy FP64 reference."""
import statistics, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from eval import load_solution_module
from spec import CaseSpec, generate_inputs
solve = load_solution_module(Path(sys.argv[1]).resolve()).solve
cases = [CaseSpec("attention", 10240, 64, 512, 512, 20, 0.05, 1),
         CaseSpec("diffusion", 1024, 64, 2048, 2048, 160, 0.05, 2),
         CaseSpec("hotspot", 8192, 64, 1024, 1024, 160, 0.05, 3, collision_mode="hotspot")]

def reference(P, M, g, c, steps, dt):
    Q, e = P @ M, np.empty(len(P))
    for r in range(0, len(P), 1024):
        S = Q[r:r + 1024] @ P.T / P.shape[1] ** 0.5
        S -= S.max(1, keepdims=True); np.exp(S, out=S); S /= S.sum(1, keepdims=True)
        e[r:r + 1024] = ((S @ P) ** 2).sum(1)
    u = g.copy(); np.add.at(u, (c[:, 0], c[:, 1]), e)
    for _ in range(steps):
        lap = np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u
        u = u + dt * (0.2 * lap - 0.1 * np.tanh(u) + 0.05 * np.sin(u))
    return u, e

total = 0
for case in cases:
    data = [generate_inputs(case, 100 + k) for k in range(2)]; ms = []
    for k in range(9):
        x = [a.copy() if isinstance(a, np.ndarray) else a for a in data[k % 2]]
        t0 = time.perf_counter(); got = solve(*x); ms.append((time.perf_counter() - t0) * 1000)
    err = max(np.max(np.abs(a - b) / (1e-6 + 1e-5 * np.abs(b))) for a, b in zip(got, reference(*data[0])))
    total += statistics.median(ms[1:])
    print(f"{case.name:10s} {statistics.median(ms[1:]):6.2f} ms   first call {ms[0]:6.1f} ms   error is {err:.1e} of the tolerance  {'PASS' if err <= 1 else 'FAIL'}", flush=True)
print(f"total      {total:6.2f} ms")
