"""The world: small colour grids and hidden transformation programs.

A grid is a list of lists of ints 0-9 (0 = background). A task is a hidden program, a chain of 1-3 primitives
with their parameters, shown through 3 example pairs; 2 more inputs are held back as the test. The creature
never sees the program, only the pairs, and the checker is exact.
"""
import random
import numpy as np

MAX_SIDE = 12


# ---------- primitives (the world's physics; the creature never sees this file's code) ----------

def _gravity_down(a):
    out = np.zeros_like(a)
    for c in range(a.shape[1]):
        col = [v for v in a[:, c] if v != 0]
        if col:
            out[a.shape[0] - len(col):, c] = col
    return out


def _crop(a):
    ys, xs = np.nonzero(a)
    if len(ys) == 0:
        return a
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _border(a, c):
    a = a.copy()
    a[0, :] = c
    a[-1, :] = c
    a[:, 0] = c
    a[:, -1] = c
    return a


def _swap(a, x, y):
    b = a.copy()
    b[a == x] = y
    b[a == y] = x
    return b


# name -> (number of colour parameters, function(array, *params))
PRIMS = {
    "flip_lr":   (0, lambda a: a[:, ::-1]),
    "flip_ud":   (0, lambda a: a[::-1, :]),
    "rot90":     (0, lambda a: np.rot90(a, -1)),
    "rot180":    (0, lambda a: np.rot90(a, 2)),
    "transpose": (0, lambda a: a.T),
    "gravity":   (0, _gravity_down),
    "crop":      (0, _crop),
    "scale2":    (0, lambda a: np.kron(a, np.ones((2, 2), dtype=a.dtype))),
    "tile2":     (0, lambda a: np.tile(a, (2, 2))),
    "mirror":    (0, lambda a: np.hstack([a, a[:, ::-1]])),
    "recolor":   (2, lambda a, x, y: np.where(a == x, y, a)),
    "swap":      (2, _swap),
    "keep":      (1, lambda a, x: np.where(a == x, x, 0)),
    "border":    (1, _border),
}


def run_program(prog, grid):
    a = np.array(grid, dtype=int)
    for name, params in prog:
        a = PRIMS[name][1](a, *params)
    return a.tolist()


def family(prog):
    return tuple(n for n, _ in prog)


# ---------- task generation ----------

def random_grid(rng, palette, need=None):
    h, w = rng.randint(3, 6), rng.randint(3, 6)
    dens = rng.uniform(0.3, 0.6)
    g = [[(rng.choice(palette) if rng.random() < dens else 0) for _ in range(w)] for _ in range(h)]
    if need is not None:
        for c in need:
            g[rng.randrange(h)][rng.randrange(w)] = c
    return g


def _params(rng, name, palette):
    k = PRIMS[name][0]
    if k == 0:
        return ()
    if name == "border":
        return (rng.choice([c for c in range(1, 10) if c not in palette]),)
    if name == "keep":
        return (rng.choice(palette),)
    if name == "recolor":
        return (rng.choice(palette), rng.choice([c for c in range(1, 10) if c not in palette]))
    if name == "swap":
        x, y = rng.sample(palette, 2)
        return (x, y)


def make_task(rng, depth, families_ok=None, tries=200):
    """A valid task of the given depth. families_ok(fam) can veto a family (used for the exam)."""
    for _ in range(tries):
        names = []
        while len(names) < depth:
            n = rng.choice(list(PRIMS))
            if names and n == names[-1]:
                continue                         # no immediate repeats (flip_lr twice is the identity)
            names.append(n)
        fam = tuple(names)
        if families_ok is not None and not families_ok(fam):
            continue
        palette = rng.sample(range(1, 10), 3)
        prog = [(n, _params(rng, n, palette)) for n in names]
        need = [c for _, p in prog for c in p if c in palette]
        pairs = []
        ok = True
        for _ in range(5):
            g = random_grid(rng, palette, need)
            out = run_program(prog, g)
            if out == g or len(out) > MAX_SIDE or len(out[0]) > MAX_SIDE:
                ok = False
                break
            pairs.append((g, out))
        if not ok or len({str(o) for _, o in pairs}) < 3:
            continue
        return dict(prog=[[n, list(p)] for n, p in prog], family=list(fam), train=pairs[:3], test=pairs[3:])
    raise RuntimeError("could not make a task")


def day_tasks(rng, day, n):
    w1 = max(0.2, 0.7 - 0.1 * (day - 1))
    w3 = min(0.35, 0.07 * (day - 1))
    w2 = 1 - w1 - w3
    return [make_task(rng, rng.choices([1, 2, 3], [w1, w2, w3])[0]) for _ in range(n)]


def exam_tasks(rng, n, seen_families):
    """Compositions whose ordered family never appeared during the days: unfamiliar on purpose."""
    seen = {tuple(f) for f in seen_families}
    return [make_task(rng, rng.choices([2, 3], [0.6, 0.4])[0], families_ok=lambda f: f not in seen)
            for _ in range(n)]


def grid_text(g):
    return "\n".join("".join(str(v) for v in row) for row in g)


def probe_grids():
    """Fixed grids for fingerprinting what a tool does (so two tools that behave the same count as one)."""
    rng = random.Random(1234)
    return [random_grid(rng, rng.sample(range(1, 10), 3)) for _ in range(12)]
