"""Bounded fan-out of tasks over worker processes."""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

from .errors import ScafError

# Test hook: abort the run after this many tasks have been registered, to
# exercise resume. Never set in normal operation.
FAULT_ENV = "SCAF_FAULT_AFTER_TASKS"


class InjectedFault(RuntimeError):
    pass


class FaultCounter:
    def __init__(self):
        raw = os.environ.get(FAULT_ENV)
        self.limit = int(raw) if raw else None
        self.done = 0

    def tick(self) -> None:
        self.done += 1
        if self.limit is not None and self.done >= self.limit:
            raise InjectedFault(f"{FAULT_ENV}={self.limit} reached")


def run_tasks(payloads, func, on_result, workers: int, initializer=None, initargs=()) -> None:
    """Run ``func(payload)`` for every payload and hand each result to ``on_result``.

    Results arrive in completion order. At most ``2 * workers`` payloads are
    in flight, so a generator that carries data (gzip streams) is consumed
    with back-pressure. With one worker everything runs in this process.
    """
    if workers <= 1:
        if initializer:
            initializer(*initargs)
        for payload in payloads:
            on_result(func(payload))
        return
    # spawn, not fork: Arrow and NumPy run threads, and forking a threaded process can deadlock.
    context = multiprocessing.get_context("spawn")
    limit = workers * 2
    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                             initializer=initializer, initargs=initargs) as pool:
        pending = set()
        try:
            for payload in payloads:
                pending.add(pool.submit(func, payload))
                while len(pending) >= limit:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        on_result(future.result())
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    on_result(future.result())
        except BrokenProcessPool as exc:
            raise ScafError(
                "INTERNAL", "a worker process died (out of memory?)",
                hint="Rerun the same command to resume; lower --workers or --chunk-rows if it "
                     "was killed for memory.") from exc
        finally:
            for future in pending:
                future.cancel()
