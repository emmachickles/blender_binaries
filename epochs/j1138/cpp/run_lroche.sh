#!/bin/bash -l
# C++ lroche evaluation of each per-night F1_opq0 fit on its own night's data (scale=yes), ORCD login node.
module use /orcd/data/kburdge/001/modulefiles; module load lcurve >/dev/null 2>&1
L=$TRM_SOFTWARE/bin/lcurve/lroche
cd ~/epochs_slide8
for n in UC_2023-03-08 UC_2023-03-10 UC_2023-03-19 UC_2024-02-06 UC_2024-02-10 UC_2024-02-11 LS_2026-05-23; do
  $L model=F1_opq0_${n}_full.fit data=${n}_full.dat noise=0 scale=yes seed=12345 nfile=1 device=null output=${n}_cpp.out nodefs > ${n}_cpp.log 2>&1
  echo "$n $(grep -i 'chi' ${n}_cpp.log | head -2 | tr '\n' ' ')"
done
