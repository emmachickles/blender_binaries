"""Run ON orcd-login (stdlib only): noise-free C++ lroche renders of the
variants over one orbit centred on t0 (401 points, expose=0)."""
import os, subprocess, re, glob
L = os.path.join(os.environ.get("TRM_SOFTWARE", "/orcd/data/kburdge/001/Software/TRM_Software"), "bin", "lcurve", "lroche")
for mod in sorted(glob.glob('v_*.mod')):
    txt = open(mod).read()
    t0 = float(re.search(r'^t0\s*=\s*(\S+)', txt, re.M).group(1))
    P = float(re.search(r'^period\s*=\s*(\S+)', txt, re.M).group(1))
    out = mod[:-4] + '.out'
    args = [L, f"model={mod}", "data=none", f"time1={t0-0.5*P!r}", f"time2={t0+0.5*P!r}",
            "ntime=401", "expose=0", "ndivide=1", "noise=0", "seed=1", "nfile=1",
            f"output={out}", "device=null", "ssfac=1", "nodefs"]
    r = subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    open(mod[:-4] + '.log', 'w').write(r.stdout + '\n--- stderr ---\n' + r.stderr)
    print(mod, r.returncode, os.path.exists(out))
# chi2 of the published model (with its trend polynomial) against g.dat
args = [L, "model=g_published.mod", "data=g.dat", "noise=0", "scale=yes", "seed=12345", "nfile=1",
        "device=null", "output=g_published_vs_gdat.out", "nodefs"]
r = subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL)
open('g_published_vs_gdat.log', 'w').write(r.stdout + '\n--- stderr ---\n' + r.stderr)
print(r.stdout[-600:])
