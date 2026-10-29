#!/bin/bash
# Render the seven J1138 per-night clay animations (60 uniform phases, 48 samples) + QA masks; 2 Blender processes at a time.
cd /home/echickle/projects/blender_astro/epochs
one() { n=$1
  rm -rf nights/frames_$n nights/masks_$n
  /snap/bin/blender -b -P render_night.py -- $n 60 nights/frames_$n 48 > nights/render_$n.log 2>&1
  QA_MASKS=1 /snap/bin/blender -b -P render_night.py -- $n 60 nights/masks_$n > nights/masks_$n.log 2>&1
  echo "$n done $(ls nights/frames_$n/*.png | wc -l) frames"; }
export -f one
printf "%s\n" UC_2023-03-08 UC_2023-03-10 UC_2023-03-19 UC_2024-02-06 UC_2024-02-10 UC_2024-02-11 LS_2026-05-23 | xargs -P 2 -I{} bash -c 'one {}'
echo ALL_NIGHTS_DONE
