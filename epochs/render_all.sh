#!/bin/bash
# Render both epochs (100 uniform phases, 128 samples), then the QA silhouette masks.
cd /home/echickle/projects/blender_astro/epochs
for e in ucam ls; do
  ( rm -rf frames_$e masks_$e
    /snap/bin/blender -b -P render_epoch.py -- $e 100 frames_$e 128 > render_$e.log 2>&1
    QA_MASKS=1 /snap/bin/blender -b -P render_epoch.py -- $e 100 masks_$e > masks_$e.log 2>&1
    echo "$e done" ) &
done
wait
echo ALL_RENDERS_DONE
