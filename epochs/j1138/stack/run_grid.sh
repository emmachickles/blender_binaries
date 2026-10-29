#!/bin/bash -l
# C++ lroche noise-free one-orbit renders (expose=0, 500 phases) of the three J1138 models, for the honesty test.
module use /orcd/data/kburdge/001/modulefiles; module load lcurve >/dev/null 2>&1
L=$TRM_SOFTWARE/bin/lcurve/lroche
cd ~/epochs_slide8/stack
for m in j1138_pub j1138_adopt j1138_opq; do
  t0=$(awk '$1=="t0"{print $3}' $m.mod); P=$(awk '$1=="period"{print $3}' $m.mod)
  T1=$(python3 -c "print(repr($t0-0.5*$P))"); T2=$(python3 -c "print(repr($t0+0.5*$P*(1-2/500)))")
  $L model=$m.mod data=none time1=$T1 time2=$T2 ntime=500 expose=0 ndivide=1 noise=0 seed=1 nfile=1 output=${m}_grid.out device=null ssfac=1 nodefs > ${m}_grid.log 2>&1
  echo "$m $(wc -l < ${m}_grid.out)"
done
