"""Process-based ring all-reduce; NumPy CPU reference, optional CuPy CUDA compute."""
import multiprocessing as mp
import queue
import time
import numpy as np


def ring(rank, world, links, gradient, step):
    """Circulate original gradients, accumulating each once (unsegmented ring)."""
    total = gradient.copy()
    packet = gradient.copy()
    for hop in range(world - 1):
        links[(rank + 1) % world].put((step, hop, packet), timeout=15)
        s, h, packet = links[rank].get(timeout=15)
        if (s, h) != (step, hop):
            raise RuntimeError('out-of-order collective')
        total += packet
    return total / world


def worker(rank, world, links, output, steps, backend, initial, fail_rank):
    try:
        xp = np
        if backend == 'cuda':
            import cupy as xp
            xp.cuda.Device(rank).use()
        rng = np.random.default_rng(100 + rank)
        x = xp.asarray(rng.normal(size=(256, 8)))
        target = xp.asarray(np.arange(1, 9) / 8)
        y = x @ target
        w = xp.asarray(initial.copy())
        for step in range(steps):
            if rank == fail_rank and step == 2:
                raise RuntimeError('injected worker failure')
            diff = x @ w - y
            local = 2 * (x.T @ diff) / len(x)
            start = time.perf_counter()
            host = local if backend == 'cpu' else xp.asnumpy(local)
            mean = ring(rank, world, links, host, step)
            w -= 0.12 * xp.asarray(mean)
            elapsed = time.perf_counter() - start
            loss = float(xp.mean((x @ w - y) ** 2))
            output.put(('step', rank, step, loss, elapsed, np.asarray(w if backend == 'cpu' else xp.asnumpy(w)).tolist()))
        output.put(('done', rank))
    except Exception as exc:
        output.put(('error', rank, str(exc)))


def train(world=3, steps=20, backend='cpu', callback=lambda event: None, initial=None, fail_rank=-1):
    if not 1 <= world <= 4 or not 1 <= steps <= 100 or backend not in ('cpu', 'cuda'):
        raise ValueError('world 1–4, steps 1–100, backend cpu/cuda')
    initial = np.zeros(8) if initial is None else np.asarray(initial, dtype=float)
    if initial.shape != (8,) or not np.isfinite(initial).all():
        raise ValueError('invalid checkpoint')
    ctx = mp.get_context('spawn')
    links = [ctx.Queue() for _ in range(world)]
    out = ctx.Queue()
    processes = [ctx.Process(target=worker, args=(r, world, links, out, steps, backend, initial, fail_rank)) for r in range(world)]
    history, weights, pending, done = [], {}, {}, set()
    try:
        for p in processes: p.start()
        while len(done) < world:
            try: event = out.get(timeout=20)
            except queue.Empty: raise RuntimeError('collective timed out') from None
            kind, rank, *payload = event
            if kind == 'error': raise RuntimeError(f'worker {rank}: {payload[0]}')
            if kind == 'done': done.add(rank); continue
            step, loss, seconds, w = payload
            weights[rank] = w
            pending.setdefault(step, {})[rank] = (loss, seconds, w)
            if len(pending[step]) == world:
                vals = list(pending.pop(step).values())
                if not all(np.allclose(vals[0][2], v[2]) for v in vals): raise RuntimeError('replicas diverged')
                row = {'step': step+1, 'loss': float(np.mean([v[0] for v in vals])), 'collective_ms': max(v[1] for v in vals)*1000, 'weights': vals[0][2]}
                history.append(row); callback(row)
        return {'history': sorted(history, key=lambda r:r['step']), 'weights': weights[0], 'workers': world, 'backend': backend}
    finally:
        for p in processes:
            if p.pid is not None:
                p.join(timeout=0.2)
                if p.is_alive(): p.terminate(); p.join(timeout=2)
        for q in links+[out]: q.cancel_join_thread(); q.close()
