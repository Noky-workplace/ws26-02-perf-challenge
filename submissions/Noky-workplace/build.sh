#!/usr/bin/env bash
set -euo pipefail
nvcc -O3 -std=c++17 -arch=sm_70 -shared -Xcompiler -fPIC,-fopenmp,-O3 legacyflow.cu -o liblegacyflow.so -lcublas -lgomp
