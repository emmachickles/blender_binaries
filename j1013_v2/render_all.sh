#!/bin/bash
# Render both views, 100 uniform phases each (one Blender process per view, run concurrently).
cd /home/echickle/projects/blender_astro/j1013_v2
for v in edgeon topdown; do
  rm -rf frames_$v
  /usr/bin/time -f "$v wall %e s" /snap/bin/blender -b -P render_clay_v2.py -- $v 100 frames_$v 128 > render_$v.log 2>&1 &
done
wait
