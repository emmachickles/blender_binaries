#!/bin/bash -l
# C++ lroche: the three J1138 O-C models on the 6-night ULTRACAM g stack (scale=yes), ORCD login node.
module use /orcd/data/kburdge/001/modulefiles; module load lcurve >/dev/null 2>&1
L=$TRM_SOFTWARE/bin/lcurve/lroche
cd ~/epochs_slide8/stack
for m in j1138_pub j1138_adopt j1138_opq; do
  $L model=$m.mod data=UCstack_g.dat noise=0 scale=yes seed=12345 nfile=1 device=null output=${m}_stack.out nodefs > ${m}_stack.log 2>&1
  echo "$m $(grep -i 'Weighted chi' ${m}_stack.log | head -1)"
done
