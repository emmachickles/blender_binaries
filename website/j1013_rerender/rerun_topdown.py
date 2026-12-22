import render_site as R
for k in ("sweep_dark", "sweep_light"):
    R.composite("topdown_" + k, R.render(k), k.split("_")[1], los="sweep")
for k in ("spin_dark", "spin_light"):
    R.composite("topdown_" + k, R.render(k), k.split("_")[1], los="spin")
