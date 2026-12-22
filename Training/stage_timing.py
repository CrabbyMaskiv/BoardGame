"""Non-overlapping host timings and optional CUDA stream spans."""
from collections import Counter
from contextvars import ContextVar
from time import perf_counter

import torch

_active = ContextVar('training_timer', default=None)


def expand_on_device(fn, *args):
    timer = _active.get()
    if timer is None or not timer.cuda:
        return fn(*args)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = fn(*args)
    end.record()
    timer.events.append((start, end))
    return result


class StageTimer:
    def __init__(self, started, cuda):
        self.started = started
        self.cuda = cuda
        self.seconds = Counter()
        self.events = []
        self.expansion_ms = 0.

    def call(self, name, fn, *args, **kwargs):
        start = perf_counter()
        token = _active.set(self) if self.cuda and name in ('inference', 'update') else None
        try:
            return fn(*args, **kwargs)
        finally:
            if token is not None:
                _active.reset(token)
            self.seconds[name] += perf_counter() - start

    def snapshot(self):
        # One fence per progress report, never per candidate, match or update.
        if self.events:
            self.events[-1][1].synchronize()
            self.expansion_ms += sum(a.elapsed_time(b) for a, b in self.events)
            self.events.clear()
        elapsed = perf_counter() - self.started
        seconds = dict(self.seconds)
        seconds['other'] = max(0., elapsed - sum(seconds.values()))
        return dict(seconds=seconds, share_pct={k: round(100*v/max(elapsed, 1e-9), 2)
                                               for k, v in seconds.items()},
                    cuda_expansion_ms=self.expansion_ms if self.cuda else None)
