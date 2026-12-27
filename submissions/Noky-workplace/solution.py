import ctypes
import math
from pathlib import Path

import torch

_lib = ctypes.CDLL(str(Path(__file__).resolve().parent / "libdiffusion.so"))
_lib.diffuse.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                         ctypes.c_int, ctypes.c_int, ctypes.c_double]
_lib.diffuse.restype = ctypes.c_int


def solve(P, M, grid, coords, steps, dt):
    p = torch.as_tensor(P, dtype=torch.float64, device="cuda")
    m = torch.as_tensor(M, dtype=torch.float64, device="cuda")
    c = torch.as_tensor(coords, dtype=torch.long, device="cuda")
    field = torch.as_tensor(grid, dtype=torch.float64, device="cuda").contiguous().clone()

    # 1. Attention energy, one value per particle
    scores = (p @ m @ p.T) / math.sqrt(p.shape[1])
    mixed = torch.softmax(scores, dim=1) @ p
    energy = (mixed * mixed).sum(dim=1)

    # 2. Add energy to the grid, keeping repeated coordinates
    field.index_put_((c[:, 0], c[:, 1]), energy, accumulate=True)

    # 3. Diffusion: one combined GPU pass per step, swapping two grids
    other = torch.empty_like(field)
    where = _lib.diffuse(field.data_ptr(), other.data_ptr(),
                         field.shape[0], field.shape[1], int(steps), float(dt))
    if where < 0:
        raise RuntimeError(f"CUDA error {-where}")
    result = other if where else field
    return result.cpu().numpy(), energy.cpu().numpy()
