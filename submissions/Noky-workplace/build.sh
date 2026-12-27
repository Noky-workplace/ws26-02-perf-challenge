#!/usr/bin/env bash
set -euo pipefail
nvcc -O3 -arch=sm_70 -shared -Xcompiler -fPIC diffusion.cu -o libdiffusion.so
