import sys; sys.path.insert(0, ".")
import os, sys, subprocess, numpy as np
from pathlib import Path
from eval import load_solution_module
T = Path(os.environ["LF"])
def ref(P, M, g, c, steps, dt, flip=0):
    S = (P @ (M @ P.T) if flip else P @ M @ P.T) / P.shape[1] ** 0.5
    A = np.exp(S - S.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
    e = ((A @ P) ** 2).sum(1); u = g.copy(); np.add.at(u, (c[:, 0], c[:, 1]), e)
    for _ in range(steps):
        lap = np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u
        u = u + dt * (0.2 * lap - 0.1 * np.tanh(u) + 0.05 * np.sin(u))
    return u, e
def err(a, b):
    if any(x.shape != y.shape or not np.isfinite(x).all() for x, y in zip(a, b)): return np.inf
    return max(np.max(np.abs(x - y) / (1e-6 + 1e-5 * np.abs(y))) for x, y in zip(a, b))
def case(k):
    r = np.random.default_rng(k); pick = lambda *v: v[r.integers(len(v))]
    N, D = pick(1, 2, 31, 128, 257, 768, 1024), pick(1, 3, 16, 32, 33, 44, 64, 128)
    H, W = pick(2, 3, 8, 17, 64, 127, 256, 512), pick(2, 3, 8, 17, 64, 127, 256, 512)
    P = r.normal(pick(0, 0, 1), pick(0.1, 1, 4), (N, D))
    M = r.normal(0, 1, (D, D)) * pick(0, 0.01, 0.5, 3)
    g = np.clip(r.uniform(-1, 1, (H, W)) * pick(0, 0.01, 1.5, 2, 10, 1000) + pick(0, 0, 1, -3), -1000, 1000)
    cell = r.integers(0, pick(H * W, H * W, 3, 1), N)
    c = np.stack([cell // W, cell % W], 1).astype(np.int64)
    steps, dt = pick(0, 1, 2, 7, 8, 9, 16, 30), float(pick(0, 0.05, 0.1, 0.25))
    if k % 2: g = np.clip(-ref(P, M, np.zeros((H, W)), c, 0, dt)[0], -1000, 1000)
    return P, M, g, c, steps, dt
if sys.argv[1] == "make":
    for k in range(400):
        x = case(k); a = ref(*x)
        if err(ref(*x, flip=1), a) < 0.05: np.savez(T / str(k), *x, *a)
    sys.exit()
n = sys.argv[1]; bad = []; tot = 0
solve = load_solution_module(Path(f"t/{n}/solution.py").resolve()).solve
for f in sorted(T.glob("*.npz"), key=lambda f: int(f.stem)):
    d = np.load(f); v = [d[f"arr_{i}"] for i in range(8)]; tot += 1
    try: q = err(solve(*[a.copy() for a in v[:4]], int(v[4]), float(v[5])), v[6:]); why = f"{q:.1f}x"
    except Exception as ex: q = np.inf; why = repr(ex)[:90]
    if not q <= 1: bad.append((v[0].size ** 2 + v[2].size * int(v[4]) * 8, f.stem, why, v))
print(f"#{n}: {len(bad)} wrong of {tot}", flush=True)
for i, (_, k, why, v) in enumerate(sorted(bad, key=lambda b: b[0])[:3]):
    print(f"   case {k} P={v[0].shape} grid={v[2].shape} steps={v[4]} dt={v[5]} error={why}", flush=True)
    b = f"bug_{n}_{k}.npz"; np.savez(b, P=v[0], M=v[1], grid=v[2], coords=v[3], steps=int(v[4]), dt=float(v[5]))
    if i == 0:
        o = subprocess.run([sys.executable, "eval.py", "--verify-hack", b, "--solution", f"t/{n}/solution.py", "--skip-build"], capture_output=True, text=True)
        print("   official:", (o.stdout.strip() or o.stderr.strip()).splitlines()[-1][:150], flush=True)
