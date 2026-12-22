"""Write lroche variants of the published g.mod (polynomial trend off) for the
C++ reference renders used by the honesty test. Runs locally."""
import re, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'g_published.mod')).read()
def setp(txt, name, val):
    pat = re.compile(rf'^({name}\s*=\s*)(\S+)(.*)$', re.M)
    assert pat.search(txt), name
    return pat.sub(lambda m: m.group(1) + str(val) + m.group(3), txt, count=1)
base = src
for p in ('slope', 'quad', 'cube'):
    base = setp(base, p, 0)
variants = {
    'full': {},
    'nodisc': {'add_disc': 0},
    'nospot': {'add_spot': 0},
    'stars': {'add_disc': 0, 'add_spot': 0},
}
for k, ch in variants.items():
    t = base
    for n, v in ch.items():
        t = setp(t, n, v)
    open(os.path.join(HERE, f'v_{k}.mod'), 'w').write(t)
print('wrote', list(variants))
