#!/bin/bash
#SBATCH -p gpu -c 4 --mem=8G --gpus-per-node=v100_pcie:1 -t 5 -o v2-%j.out
[ -f /shared/modules/init.sh ] && source /shared/modules/init.sh
[ "$(nvidia-smi -L | wc -l)" = 1 ] && export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 LF=/tmp/lf_$SLURM_JOB_ID
mkdir -p "$LF"; trap 'rm -r "$LF"' EXIT
S=submissions/Noky-workplace
nvidia-smi --query-gpu=name,uuid,pcie.link.gen.max,pcie.link.width.current --format=csv,noheader
module purge; for m in $(cat $S/modules.txt); do module load "$m"; done
(cd $S && bash build.sh) || { echo "BUILD FAILED"; exit 1; }
python3 v2test/sweep.py $S/solution.py 2>&1 | tail -40
[ -f best.txt ] || exit 1
export LF_CFG=$(cat best.txt)
python3 eval.py --solution $S/solution.py --suite public --trials 5 --skip-build 2>&1 | grep -E 'PASS|FAIL|SCORE|Trial'
python3 v2test/stress.py x 45
python3 v2test/fuzz.py make
mkdir -p t/new; cp $S/*.* t/new/; timeout 90 python3 v2test/fuzz.py new 2>&1 | tail -5
echo FINISHED
