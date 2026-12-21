#!/bin/sh
set -eu
scale=${1:-./build/scale}
export OMP_DYNAMIC=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
echo 'case,n,thread_limit,cells,free_dofs,iterations,relative_residual,setup_s,solve_s,peak_MiB,dz_um'
for n in 4 8 12 16 24 32 36; do "$scale" cube "$n"; done
for n in 8 16 24 32 48 64 96; do "$scale" plate "$n"; done
for n in 16 32 64; do "$scale" stack "$n"; done
for t in 1 2 4 8; do OMP_NUM_THREADS=$t "$scale" cube 12; done
