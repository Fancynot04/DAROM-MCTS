"""Bound V4 episode concurrency without sharing live SUMO or model state."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import json
from pathlib import Path
from threading import Event
from time import perf_counter

from src.experiment_tracking import atomic_json


DEFAULTS = Path(__file__).resolve().parents[1] / "conf/j2-mcts-v4-runtime.json"
EVALUATION_SEARCHES = (128, 64)


def configure(spec):
    """Resolve runtime defaults without modifying the caller's per-model settings."""
    if "gradient_steps" in spec and spec["stage"] != "iterate":
        raise ValueError("gradient_steps requires stage=iterate")
    if spec["stage"] not in ("iterate", "evaluate"):
        return spec
    defaults = json.loads(DEFAULTS.read_text())
    evaluation = spec["stage"] == "evaluate"
    search = {**defaults["search"], **spec.get("search", {})}
    environments = spec.get("environments", defaults["evaluation_environments_per_budget"]
                            if evaluation else defaults["training_environments"])
    cap = spec.get("max_search_workers", defaults["max_search_workers"])
    slots = environments
    if evaluation:
        for budgets in (defaults["evaluation_searches"], spec.get("evaluation_searches", EVALUATION_SEARCHES)):
            if budgets not in (list(EVALUATION_SEARCHES), EVALUATION_SEARCHES):
                raise ValueError("Parallel evaluation requires exactly [128, 64]")
        if spec.get("parallel_budgets", True) is not True:
            raise ValueError("Parallel evaluation requires parallel_budgets=true")
    if any(type(n) is not int or n < 1 for n in (environments, cap, search["workers"])):
        raise ValueError("Expected positive integer environments, workers and max_search_workers")
    if evaluation:
        slots *= len(EVALUATION_SEARCHES)
    if slots * search["workers"] > cap:
        raise ValueError(f"{slots} environments × {search['workers']} workers exceeds max_search_workers={cap}")
    result = dict(spec, environments=environments, search=search, max_search_workers=cap,
                  concurrent_environments=slots)
    if evaluation:
        result.update(evaluation_searches=list(EVALUATION_SEARCHES), parallel_budgets=True)
    else:
        steps = spec.get("gradient_steps", "auto")
        if steps != "auto":
            if type(steps) is not int or steps <= 0:
                raise ValueError("gradient_steps must be auto or a positive integer")
            if spec.get("fit", {}).get("epochs") != 1:
                raise ValueError("Fixed gradient_steps requires fit.epochs=1")
        result["gradient_steps"] = steps
        mode = spec.get("async_validation", defaults["async_validation"])
        if type(mode) is not bool:
            raise ValueError("async_validation must be boolean")
        result["async_validation"] = mode and "validation" in spec and slots > 1
    return result


class TrainingSchedule:
    """A single FIFO episode pool serves collection, branches and one pending validation."""

    def __init__(self, spec, launch):
        self.launch = launch
        self.environments = spec["environments"]
        self.asynchronous = spec["async_validation"]
        self.pending = None
        self.stack = ExitStack()
        self.validation_times = []

    def __enter__(self):
        if self.asynchronous:
            self.pool = self.stack.enter_context(ThreadPoolExecutor(self.environments))
            self.validation = self.stack.enter_context(ThreadPoolExecutor(1))
        return self

    def episode(self, folder):
        if self.asynchronous:
            # Only one outstanding request per calling thread. No group reserves
            # the whole queue while another group waits for an episode slot.
            return self.pool.submit(self.launch, folder).result()
        return self.launch(folder)

    def check(self, *, wait=False):
        if self.pending is not None and (wait or self.pending.done()):
            self.pending.result()
            self.pending = None

    def validate(self, collect, job, folder, seeds, index):
        self.check(wait=True)

        def validate_frozen():
            start = perf_counter()
            collect(job, folder, seeds, index, 1, run_episode=self.episode)
            self.validation_times.append(dict(checkpoint=job["checkpoint"], episodes=len(seeds),
                                              wall_s=perf_counter() - start))

        if self.asynchronous:
            self.pending = self.validation.submit(validate_frozen)
        else:
            validate_frozen()

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.check(wait=True)
        finally:
            self.stack.close()


def evaluate(collect, launch, job, spec, output, index):
    """Only publish total elapsed time after both independent groups succeeded."""
    start = perf_counter()
    stop = Event()

    def episode(folder):
        if stop.is_set():
            raise RuntimeError("Parallel evaluation stopped after a failed budget")
        return launch(folder)

    def group(limit):
        evaluation = dict(job, search=dict(job["search"], searches=limit))
        collect(evaluation, output / f"search-{limit}", spec["seeds"], index, spec["environments"],
                native=Path(spec["native"]) if spec.get("native") else None, run_episode=episode)

    with ThreadPoolExecutor(len(EVALUATION_SEARCHES)) as pool:
        futures = [pool.submit(group, limit) for limit in EVALUATION_SEARCHES]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            stop.set()
    atomic_json(output / "timing.json", dict(wall_s=perf_counter() - start, searches=EVALUATION_SEARCHES,
                                             episodes_per_budget=len(spec["seeds"]),
                                             parent_hash=job["parent_hash"]))
