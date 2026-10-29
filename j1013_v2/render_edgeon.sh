#!/bin/bash
# Re-render the edge-on view only (100 uniform phases).
cd /home/echickle/projects/blender_astro/j1013_v2
rm -rf frames_edgeon
/usr/bin/time -f "edgeon wall %e s" /snap/bin/blender -b -P render_clay_v2.py -- edgeon 100 frames_edgeon 128 > render_edgeon.log 2>&1
