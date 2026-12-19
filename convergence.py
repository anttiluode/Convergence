"""Convergence: separate finding a plausible program from testing it."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

from grids import make_task, random_grid, run_program
from maps import Atlas, Pixels, RandomNet, Residual, bind_colours, rank

HERE = Path(__file__).parent


def predict(chain, grids, apply):
    for name in chain:
        grids = apply(name, grids)
    return grids


def merge(first, second, limit):
    streams = [iter(first), iter(second)]
    seen = set()
    for i in range(limit):
        for j in (i % 2, 1-i % 2):
            chain = next((p for p in streams[j] if p not in seen), None)
            if chain:
                break
        if not chain:
            return
        seen.add(chain)
        yield chain


def commit(train, trace, apply):
    current, goal = map(list, zip(*train))
    history = {(): current}
    for path in trace:
        result = apply(path[-1], history[path[:-1]])
        history[path] = result
        if result == goal:
            return path, len(history)-1
    return (), len(history)-1


def alternatives(train, names, apply):
    """Include steps invisible on all demonstrations, e.g. a redundant crop."""
    current, target = map(list, zip(*train))
    front = {(): current}
    fits = []
    for name in names:
        out = apply(name, current)
        front[(name,)] = out
        if out == target:
            fits.append((name,))
    for prefix, grids in list(front.items())[1:]:
        for name in names:
            if apply(name, grids) == target:
                fits.append(prefix+(name,))
    return fits


def probes(train, seed):
    rng = random.Random(seed)
    palette = sorted({x for g, _ in train for row in g for x in row if x})
    pool = [random_grid(rng, palette) for _ in range(16)]
    # Include sparse asymmetric witnesses with an empty margin.
    for colour in palette:
        for i, j in [(1, 1), (2, 3)]:
            grid = [[0]*5 for _ in range(4)]
            grid[i][j] = colour
            pool.append(grid)
    return pool


def choose(fits, pool, apply, early=False):
    """Expected eliminations under a uniform prior on syntactic programs."""
    best = None
    work = 0
    for g in pool:
        guesses = [predict(p, [g], apply)[0] for p in fits]
        work += len(fits)
        groups = Counter(str(y) for y in guesses)
        gain = len(fits)**2 - sum(n*n for n in groups.values())
        if gain and (not best or gain > best[0]):
            best = (gain, g, guesses)
        if early and gain:
            break
    return best, work


def question(fits, chosen, observe):
    if not chosen:
        return fits[0], None
    _, grid, guesses = chosen
    answer = observe(grid)
    remain = [p for p, y in zip(fits, guesses) if y == answer]
    other = next((i for i, y in enumerate(guesses) if y != guesses[0]), 0)
    return (remain[0] if remain else ()), dict(grid=grid, answer=answer, before=guesses[0],
            rival=fits[other], other=guesses[other], survivors=len(remain))


def investigate(train, fits, apply, observe, seed, memory):
    """Each arm gets its own observation allowance. No tests or program labels here."""
    result = {}
    pool = probes(train, seed)
    if len(fits) < 2:
        for policy in ('random', 'active', 'first', 'memory'):
            result[policy] = (fits[0] if fits else (), None, 0)
        return result
    cold, work = choose(fits, pool, apply)
    # Matched random control asks exactly when the active policy asks.
    g = pool[0]
    random_test = (0, g, [predict(p, [g], apply)[0] for p in fits]) if cold else None
    result['random'] = (*question(fits, random_test, observe), len(fits) if cold else 0)
    result['active'] = (*question(fits, cold, observe), work)
    first, first_cost = choose(fits, pool, apply, early=True)
    result['first'] = (*question(fits, first, observe), first_cost)
    remembered, cost = choose(fits, memory, apply, early=True)
    if not remembered:
        remembered, cost = first, cost+first_cost
    result['memory'] = (*question(fits, remembered, observe), cost)
    if remembered:
        witness = remembered[1]
        memory[:] = [witness] + [x for x in memory if x != witness][:7]
    return result


def saved_trace(entry, train, names):
    signature, codes = entry
    if hashlib.sha256(json.dumps([train, names]).encode()).hexdigest() != signature:
        raise ValueError('Saved Qwen trace does not match these examples and tools')
    return [tuple(names[i] for i in path) for path in codes]


def evaluate(task, i, args, encoder, archive, memory):
    train = task['train']
    names, apply = bind_colours(train)
    def trace(model):
        if hasattr(model, 'cache'):
            model.cache.clear()
        atlas = Atlas(model, names, apply, args.seed+100000, 24)
        return rank(train, names, apply, atlas, args.budget)
    eye = trace(Pixels())
    mind = saved_trace(archive[i], train, names)[:args.budget] if archive else trace(encoder)
    streams = dict(eye=eye, mind=mind, combined=merge(mind, eye, args.budget))
    decisions = {k: commit(train, stream, apply) for k, stream in streams.items()}
    fits = alternatives(train, names, apply)
    best = decisions['combined'][0]
    if best:
        fits.remove(best)
        fits.insert(0, best)
    def observe(grid):
        return run_program(task['prog'], grid)
    experiments = investigate(train, fits, apply, observe, args.seed*10000+i, memory)
    # A missing hypothesis is different from uncertainty among surviving ones.
    # Retry only on contradiction. Keep the same single observation.
    path, query, cost = experiments['active']
    extra_checks = 0
    expanded_apply = apply
    if not path:
        evidence = list(train)
        if query:
            evidence.append((query['grid'], query['answer']))
        wider, expanded_apply = bind_colours(evidence, expand=True)
        extra_checks = len(wider)*(len(wider)+1)
        candidates = alternatives(evidence, wider, expanded_apply)
        path = candidates[0] if candidates else ()
    # The judge alone uses test grids, after all policies have committed.
    inputs, want = map(list, zip(*task['test']))
    def grade(path):
        return dict(path=path, right=bool(path) and predict(path, inputs, apply) == want)
    scores = {k: dict(**grade(path), checks=n) for k, (path, n) in decisions.items()}
    scores['audit'] = dict(**grade(fits[0] if fits else ()), checks=len(names)*(len(names)+1))
    for k, (choice, observation, work) in experiments.items():
        scores[k] = dict(**grade(choice), query=observation, predictions=work)
    scores['expand'] = dict(path=path, right=bool(path) and predict(path, inputs, expanded_apply) == want,
                            query=query, predictions=cost, checks=extra_checks)
    return dict(id=i+1, train=train, test=task['test'],  truth=task['prog'], scores=scores, fits=len(fits),
                agree=bool(decisions['eye'][0]) and decisions['eye'][0] == decisions['mind'][0])


def summarize(rows):
    totals = {}
    for key in rows[0]['scores']:
        scores = [r['scores'][key] for r in rows]
        totals[key] = dict(right=sum(s['right'] for s in scores),
                           questions=sum(bool(s.get('query')) for s in scores),
                           checks=sum(s.get('checks', 0) for s in scores),
                           predictions=sum(s.get('predictions', 0) for s in scores))
    return totals


def run(args):
    archive = encoder = None
    if args.mind == 'replay':
        archive = json.loads((HERE/'block8.json').read_text())
        if args.seed != 731 or args.tasks > len(archive) or args.budget > 80:
            raise ValueError('Replay requires seed 731, up to 100 tasks and at most 80 checks')
    elif args.mind == 'random':
        encoder = RandomNet()
    else:
        encoder = Residual('Qwen/Qwen3-1.7B', 8, randomized=args.mind=='untrained')
    rng = random.Random(args.seed)
    memory, rows = [], []
    for i in range(args.tasks):
        task = make_task(rng, 2)
        row = evaluate(task, i, args, encoder, archive, memory)
        rows.append(row)
        if (i+1) % 10 == 0:
            print(i+1, '/', args.tasks, 'active right', sum(r['scores']['active']['right'] for r in rows), flush=True)
    return dict(settings=vars(args), rows=rows, summary=summarize(rows), memory=memory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mind', choices=['replay', 'random', 'qwen', 'untrained'], default='replay')
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--tasks', type=int, default=100)
    parser.add_argument('--budget', type=int, default=80)
    args = parser.parse_args()
    if min(args.tasks, args.budget) <= 0:
        parser.error('Positive tasks and budget required')
    started = time.perf_counter()
    data = run(args)
    data['seconds'] = time.perf_counter()-started
    out = Path('runs') / (time.strftime('%Y%m%d-%H%M%S')+'_'+args.mind+'_'+str(time.time_ns())[-6:])
    out.mkdir(parents=True)
    raw = json.dumps(data)
    (out/'results.json').write_text(raw, encoding='utf8')
    page = (HERE/'lab.html').read_text(encoding='utf8')
    (out/'lab.html').write_text(page.replace('/*RESULT*/null', raw.replace('<', r'\u003c')), encoding='utf8')
    for k, v in data['summary'].items():
        print(k, v)
    print(out/'lab.html')


if __name__ == '__main__':
    main()
