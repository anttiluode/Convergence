"""Feature maps and local bearings adapted from anttiluode/GridPuzzles (MIT)."""
import random
import numpy as np
from grids import PRIMS, random_grid, run_program

def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


class Pixels:
    """A CPU control. Compare occupancy and colour at relative positions."""
    def encode(self, grids):
        rows = []
        for grid in grids:
            a = np.asarray(grid)
            h, w = a.shape
            y, x = (np.arange(6) + .5) / 6, (np.arange(6) + .5) / 6
            sample = a[np.ix_((y*h).astype(int), (x*w).astype(int))]
            rows.append(np.r_[np.eye(10)[sample].ravel(), 4*np.log([h, w])])
        return np.asarray(rows, dtype=np.float32)


class Residual:
    """Read Qwen after a zero-based block, on the same final marker in every row."""
    def __init__(self, model, block, randomized=False):
        import torch
        from types import SimpleNamespace
        from transformers import AutoModel, AutoConfig, AutoTokenizer
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        dtype = torch.bfloat16 if device == 'cuda' else torch.float32
        tok = AutoTokenizer.from_pretrained(model)
        config = AutoConfig.from_pretrained(model)
        if not 0 <= block < config.num_hidden_layers - 1:
            raise ValueError('Choose a block before the final normalization')
        # One extra block keeps the requested state before final RMSNorm.
        config.num_hidden_layers = block + 2
        if getattr(config, 'layer_types', None):
            config.layer_types = config.layer_types[:block+2]
        if randomized:
            torch.manual_seed(741)
            net = AutoModel.from_config(config).to(dtype=dtype)
        else:
            net = AutoModel.from_pretrained(model, config=config, dtype=dtype)
        self.lm = SimpleNamespace(torch=torch, device=device, tok=tok, model=net.to(device).eval())
        print(model, device, 'random' if randomized else 'pretrained', flush=True)
        if self.lm.tok.pad_token_id is None:
            self.lm.tok.pad_token = self.lm.tok.eos_token
        self.block = block
        self.cache = {}
        self.batches = 0
        if not 0 <= block < self.lm.model.config.num_hidden_layers - 1:
            raise ValueError('Choose a block before the final normalization')

    def encode(self, grids):
        texts = ['Grid\n' + '\n'.join(' '.join(map(str, r)) for r in g) + '\nEnd' for g in grids]
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            self.cache.update(zip(missing, self._batch(missing)))
        return np.stack([self.cache[t] for t in texts])

    def _batch(self, texts):
        lm = self.lm
        rows = []
        with lm.torch.inference_mode():
            for i in range(0, len(texts), 4):
                self.batches += 1
                batch = lm.tok(texts[i:i+4], padding=True, return_tensors='pt').to(lm.device)
                # Works with left or right padding. Avoid vocab logits.
                idx = batch.attention_mask.size(1) - 1 - batch.attention_mask.flip(1).long().argmax(1)
                states = lm.model(**batch, use_cache=False, output_hidden_states=True).hidden_states
                rows.append(states[self.block+1][lm.torch.arange(len(idx), device=lm.device), idx].float().cpu().numpy())
                del states
        return np.concatenate(rows)


class Atlas:
    """Estimate a tool's local displacement from its effects on independent probes."""
    def __init__(self, encoder, names, apply, seed, count):
        self.encoder = encoder
        rng = random.Random(seed)
        probes = [random_grid(rng, rng.sample(range(1, 10), 3)) for _ in range(count)]
        self.base = encoder.encode(probes)
        self.origin = self.base.mean(0)
        self.keys = self.normalize(self.base - self.origin)
        self.effects = {}
        self.valid = {}
        for name in names:
            outputs = apply(name, probes)
            valid = np.array([isinstance(g, list) for g in outputs])
            self.valid[name] = valid
            delta = np.zeros_like(self.base)
            if valid.any():
                delta[valid] = encoder.encode([g for g in outputs if isinstance(g, list)]) - self.base[valid]
            self.effects[name] = delta

    @staticmethod
    def normalize(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    def predict(self, current):
        sim = self.normalize(current - self.origin) @ self.keys.T
        weights = np.exp(5 * sim)
        predictions = {}
        for name, effect in self.effects.items():
            w = weights * self.valid[name]
            w /= np.maximum(w.sum(1, keepdims=True), 1e-8)
            predictions[name] = unit((w @ effect).ravel())
        return predictions


def bearings(goal, incoming, predictions):
    """LooseQualia3 recut, in coordinates rotated so the goal is straight ahead."""
    forward = unit(goal.ravel())
    if incoming is None:
        incoming = max(predictions.values(), key=lambda d: d @ forward)
    u = unit(incoming.ravel())
    side = unit(u - (u @ forward) * forward)
    if abs(side @ forward) > 1e-3:  # collinear within float32 precision
        side = np.zeros_like(forward)
    out = {}
    for name, d in predictions.items():
        a, b = float(d @ forward), float(d @ side)
        plane = min(1., float(np.hypot(a, b)))
        out[name] = dict(cosine=a, plane=plane, degrees=float(np.degrees(np.arctan2(b, a))),
                         score=a - .25*(1-plane))
    return out


def bind_colours(train, expand=False):
    # Enumerate arguments from visible palettes only. Never inspect a hidden program.
    before, after = ({c for pair in train for row in pair[i] for c in row if c} for i in (0, 1))
    if expand:
        before = after = set(range(1, 10))
    steps = {}
    for name, (arity, _) in PRIMS.items():
        if not arity:
            params = [()]
        elif arity == 1:
            params = [(x,) for x in sorted(after if name == 'border' else before)]
        else:
            params = [(x, y) for x in sorted(before) for y in sorted(after if name == 'recolor' else before)
                      if x != y and (name != 'swap' or x < y)]
        for p in params:
            steps[name + (str(p) if p else '')] = (name, p)

    def apply(name, grids):
        return [run_program([steps[name]], g) for g in grids]
    return list(steps), apply



class RandomNet:
    """Fixed random nonlinear mapping of the same pixels. No learned parameters."""
    def __init__(self):
        self.w = np.random.default_rng(42).standard_normal((362, 256)).astype(np.float32)/10

    def encode(self, grids):
        return np.maximum(Pixels().encode(grids) @ self.w, 0)


def rank(train, names, apply, atlas, budget):
    """Emit checked prefixes in GridPuzzles navigator order, stopping at first fit."""
    current, target = map(list, zip(*train))
    start, end = np.split(atlas.encoder.encode(current + target), 2)
    paths = [((), current)]
    trace = []
    for depth in (1, 2):
        choices = []
        positions = ([start] if depth == 1 else
                     np.split(atlas.encoder.encode([g for _, gs in paths for g in gs]), len(paths)))
        for pos, (prefix, grids) in zip(positions, paths):
            metrics = bearings(end-pos, None if depth == 1 else pos-start, atlas.predict(pos))
            for name in names:
                choices.append((metrics[name]['score'], prefix + (name,), grids))
        paths = []
        for _, chain, grids in sorted(choices, key=lambda x: -x[0]):
            outputs = apply(chain[-1], grids)
            trace.append(chain)
            if outputs == target or len(trace) >= budget:
                return trace
            if outputs != grids and depth == 1:
                paths.append((chain, outputs))
        if not paths:
            break
    return trace
