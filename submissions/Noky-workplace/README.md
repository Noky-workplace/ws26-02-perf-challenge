# Noky-workplace — LegacyFlow

- **Stack:** `pytorch/2.6-cu124`, `gcc/13`, `cuda/12.4`
- **Precision:** FP64 throughout

## Approach

1. **Measure first.** On `public_bench`, diffusion took about 50% of the time and attention only 4%, so I worked on diffusion.
2. **One combined diffusion pass.** The PyTorch version ran about 18 separate GPU operations per step, each going over the whole grid. `diffusion.cu` does all of them in one CUDA kernel: each cell reads 5 values and writes 1.
3. **Two grids.** Each step reads the old grid and writes the new one, then swaps them. Updating a single grid in place would cause a race condition.
4. **Attention and grid deposits** use PyTorch: matrix products, `softmax`, and an accumulating `index_put_` so particles sharing a cell are all counted.

## Public results (`v100_pcie`)

- `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS, largest absolute error 1.1e-13.
- Time for `public_bench`, from my own timing script (not `eval.py`). Median of 10 different inputs, two runs:

| Version | Diffusion | Whole `solve` |
|---|---:|---:|
| PyTorch `roll` | 3.38 / 3.27 ms | 6.18 / 5.89 ms |
| This version | 0.22 / 0.20 ms | 2.79 / 2.57 ms |

- Also checked: `steps=0`, `dt=0`, one particle, 2-cell-wide grids, repeated coordinates, and the example hack case.

## What did not work

- **FP32 attention:** energy passed, but the final grid failed on 7 of 10 `public_bench` inputs. Grid values close to zero leave only about 1e-6 of allowed error.
- **Low-order Taylor expansion of the softmax:** scores reach about ±23, so it would need about 50 terms.

## AI usage

I used ChatGPT and Claude for analysis, code and tests. I ran the GPU jobs on the cluster myself.
