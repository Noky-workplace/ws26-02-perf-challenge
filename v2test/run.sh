#!/bin/bash
#SBATCH -p gpu -c 4 --mem=8G --gpus-per-node=v100_pcie:1 -t 15 -o v2-%j.out
[ -f /shared/modules/init.sh ] && source /shared/modules/init.sh
[ "$(nvidia-smi -L | wc -l)" = 1 ] && export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 LF=/tmp/lf_$SLURM_JOB_ID
mkdir -p "$LF"; trap 'rm -r "$LF"' EXIT
S=submissions/Noky-workplace OLD=$HOME/ws26-02-perf-challenge/solution.py
nvidia-smi --query-gpu=name,uuid,pcie.link.gen.max,pcie.link.width.current --format=csv,noheader
echo "##### 1. Old version"
module purge; module load pytorch/2.6-cu124 gcc/13 cuda/12.4
python3 v2test/bench.py old "$OLD" 2>&1 | tail -3
echo "##### 2. New version"
module purge; for m in $(cat $S/modules.txt); do module load "$m"; done
python3 eval.py --solution $S/solution.py --suite public --trials 5 2>&1 | grep -vE '^$|^-+$' || exit 1
python3 v2test/bench.py new $S/solution.py 2>&1 | tail -5
nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current,clocks.sm --format=csv,noheader
echo "##### 3. Random legal inputs"
rm -f "$LF"/*; python3 v2test/fuzz.py make
mkdir -p t/new; cp $S/* t/new/; timeout 200 python3 v2test/fuzz.py new 2>&1 | tail -5
echo FINISHED
