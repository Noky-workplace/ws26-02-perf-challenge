"""Try every version on made-up cases of roughly official size, then save the fastest choice."""
import ctypes, statistics, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from eval import load_solution_module
from spec import CaseSpec, check_accuracy, generate_inputs
sol = load_solution_module(Path(sys.argv[1]).resolve())
lib, solve = sol._lib, sol.solve
cases = [CaseSpec("attention", 10240, 64, 512, 512, 20, 0.05, 1),
         CaseSpec("diffusion", 1024, 64, 2048, 2048, 160, 0.05, 2),
         CaseSpec("hotspot", 8192, 64, 1024, 1024, 160, 0.05, 3, collision_mode="hotspot")]
data = [[generate_inputs(c, 100 + t) for t in range(2)] for c in cases]
lib.lf_tune(0, 1024, 0, 0)
want = [solve(*d[0]) for d in data]

def run(diff, rows, pack, trials=6):
    lib.lf_tune(diff, rows, 0, pack)
    med = []
    for c, d, w in zip(cases, data, want):
        ms = []
        for t in range(-1, trials):
            x = [a.copy() if isinstance(a, np.ndarray) else a for a in d[t % 2]]
            t0 = time.perf_counter(); r = solve(*x); dt = (time.perf_counter() - t0) * 1000
            if t >= 0: ms.append(dt)
            if t == 0 and not check_accuracy(*r, *w)[0]: print("  WRONG ANSWER", c.name, diff, rows, pack)
        med.append(statistics.median(ms))
    print(f"diff={diff} rows={rows:5d} pack={pack} | " + " ".join(f"{m:6.2f}" for m in med) + f" | {sum(med):6.2f}", flush=True)
    return sum(med)

print("                        | attn   diffu  hotsp  | total")
best = min((run(0, 1024, p), p) for p in (0, 1))[1]
diff = min((run(v, 1024, best), v) for v in range(1, 9))[1]
rows = min((run(diff, r, best), r) for r in (256, 512, 1024, 2048, 4096))[1]
run(diff, rows, 1 - best)
print("BEST", diff, rows, best)
Path("best.txt").write_text(f"{diff},{rows},{best}")
print("Time of each part in ms, one after another:")
print("            up  setup scores    exp    sum energy  diffu   down")
lib.lf_tune(diff, rows, 1, best)
t = (ctypes.c_double * 8)()
for c, d in zip(cases, data):
    solve(*d[0]); lib.lf_times(t)
    for k in range(4): solve(*d[k % 2])
    lib.lf_times(t)
    print(f"{c.name:9s}", " ".join(f"{v / 4:6.2f}" for v in t))
