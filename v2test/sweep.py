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
lib.lf_tune(0, 1024, 0, 0, 0, 1, 0)
want = [solve(*d[0]) for d in data]
print(f"link {lib.lf_link():.1f} GB/s")
KEYS = ["diff", "rows", "pack", "sum", "parts", "band"]

def run(cfg, trials=6):
    diff, rows, pack, total, group, band = cfg
    lib.lf_tune(diff, rows, 0, pack, total, group, band)
    med = []
    for c, d, w in zip(cases, data, want):
        ms = []
        for t in range(-1, trials):
            x = [a.copy() if isinstance(a, np.ndarray) else a for a in d[t % 2]]
            t0 = time.perf_counter()
            try: r = solve(*x)
            except RuntimeError as e: print(cfg, c.name, e, flush=True); return 1e9
            dt = (time.perf_counter() - t0) * 1000
            if t >= 0: ms.append(dt)
            if t == 0 and not check_accuracy(*r, *w)[0]: print("  WRONG ANSWER", c.name, cfg)
        med.append(statistics.median(ms))
    print(" ".join(f"{k}={v:<4d}" for k, v in zip(KEYS, cfg)) + "| " + " ".join(f"{m:6.2f}" for m in med) + f" | {sum(med):6.2f}", flush=True)
    return sum(med)

best = (8, 4096, 3, 3, 0, 576)  # the best one of the previous test
print(" " * 58 + "| attn   diffu  hotsp  | total")
score = run(best)
for key, values in [(4, (1, 2, 4, 6, 8)), (0, (24, 26, 27, 28, 36, 46, 48, 56, 58, 66)), (5, (384, 768)), (4, (3, 5, 12)), (2, (1,))]:
    base = best
    for v in values:
        cfg = base[:key] + (v,) + base[key + 1:]
        got = run(cfg)
        if got < score:
            score, best = got, cfg
print("BEST", best, f"{score:.2f} ms")
Path("best.txt").write_text(",".join(map(str, best)))
print("Time of each part in ms, one after another:")
print("            up  setup scores    exp    sum energy  diffu   down")
lib.lf_tune(best[0], best[1], 1, *best[2:])  # the timed run does not overlap anything
t = (ctypes.c_double * 8)()
for c, d in zip(cases, data):
    solve(*d[0]); lib.lf_times(t)
    for k in range(4): solve(*d[k % 2])
    lib.lf_times(t)
    print(f"{c.name:9s}", " ".join(f"{v / 4:6.2f}" for v in t))
