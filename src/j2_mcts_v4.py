"""DAROM-MCTS V4: replay verified demonstrations, iterate, or evaluate frozen weights."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
import gzip
from importlib import import_module
import json
from math import ceil, exp, isfinite, log
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from time import perf_counter
from xml.etree import ElementTree as ET

from src.j2_mcts_fork import ForkDeadline, bootstrap_affinity, episode_writers, restore_affinity

# Only internal episode subprocesses pass --replay-backend fork.
_affinity = bootstrap_affinity() if __name__ == "__main__" else None

from numpy.random import default_rng

from src.experiment_tracking import atomic_json, evaluation_fingerprint, sha256
from src.j2_mcts import (ACTION_ORDER, DT, EGO, FEASIBLE, FORMAL_SEEDS, advance_macro,
                         episode_metrics, jsonl, make_worker, normalize_ids, sample)
from src.j2_mcts_v4_runtime import Branches, adjudicate, capture, inference, plan
from src.j2_mcts_v4_schedule import EVALUATION_SEARCHES, TrainingSchedule, configure, evaluate
from src.j2_mcts_v4_train import FitConfig, FixedProbes, ReplayWindow, fit
from src.j2_mcts_v4_tree import Outcome, RootNoise, SearchConfig

if _affinity is not None:
    restore_affinity(_affinity)


EVALUATION_MICROSTEPS = 1200


def contract_for(name):
    contract = import_module(name).contract
    if (not contract.version or contract.obs_dim < 1 or not callable(contract.observe)
            or not callable(contract.outcome)):
        raise ValueError("Invalid V4-A driving contract")
    return contract


def latency(times):
    times = sorted(times)
    n = len(times)
    over = sum(t > .5 for t in times)
    return dict(submissions=n, p50_s=median(times) if n else None, p95_s=times[ceil(.95*n)-1] if n else None,
                p99_s=times[ceil(.99*n)-1] if n else None,
                max_s=times[-1] if n else None,
                within_500ms_fraction=(n - over) / n if n else None,
                over_500ms=over, over_500ms_fraction=over / n if n else None)


def checked_input(job):
    seed = job["seed"]
    config = Path(job["traffic"]) / "inputs" / "medium" / str(seed) / "episode.sumocfg"
    root = ET.parse(config).getroot()
    if (int(root.find("random_number/seed").get("value")) != seed
            or sha256(config) != job["entry"]["config_sha256"]):
        raise ValueError("Traffic configuration or seed mismatch")
    return config


def teacher_actions(folder, runtime):
    summary = json.loads((folder / "summary.json").read_text())
    if (not summary["terminal"] or summary["error"] or not summary["search"]["backup"]
            or summary["search"]["root_selection"] != "visits" or summary["search"]["extended_braking"]
            or any(summary["runtime"][k] != runtime[k] for k in
                   ("seed", "config_sha256", "route_sha256", "net_sha256"))):
        raise ValueError("Expected complete matched V3-B episode")
    with (folder / "decisions.jsonl").open() as stream:
        for line in stream:
            decision = json.loads(line)
            if not decision["applied"]:
                raise ValueError("Incomplete V3-B driving trace")
            yield decision


def verify_teacher_end(teacher, env, outcome, terminal):
    """V3-B emits a final placeholder when an exit was missed at a decision boundary."""
    if terminal is None and outcome.reason == "Missed Exit":
        marker = next(teacher, None) or {}
        end = marker.get("terminal") or {}
        if (marker.get("step") != env.active_steps[EGO]
                or marker.get("fallback") != "terminal_before_decision"
                or end.get("before_action") is not True or end.get("reason") != outcome.reason
                or end.get("effective_time") != env.world.conn.simulation.getTime()):
            raise ValueError("Teacher replay diverged at pre-action exit")
    if next(teacher, None) is not None:
        raise ValueError("Unconsumed teacher actions")


def training_noise(job):
    if job["stage"] != "collect":
        return None
    # Each environment has a private stream, independent of branch completion order.
    key = [job["training_seed"], job["round"], job["seed"]]
    rng = default_rng(key + ([1] if "branch" in job else []))
    if job.get("search", {}).get("root_mode", "puct") != "puct":
        scale = job["root_noise"]["gumbel_scale"]
        return lambda root: {i: float(rng.gumbel(scale=scale)) for i in root.edges}
    return partial(RootNoise(**job["root_noise"]).mix, rng=rng)


def exploration_options(spec):
    temperature = spec.get("visit_temperature", 0.)
    probability = spec.get("branch_probability", 0.)
    for v in (temperature, probability):
        if type(v) not in (float, int) or not isfinite(v) or v < 0:
            raise ValueError("Training exploration parameters must be finite nonnegative numbers")
    if probability > 1:
        raise ValueError("Invalid branch probability")
    if temperature and spec["search"].get("root_mode", "puct") != "puct":
        raise ValueError("Visit sampling requires PUCT, not Gumbel selection")
    return dict(visit_temperature=temperature, branch_probability=probability)


def sample_visits(row, temperature, rng):
    # visits already excludes proven failures. Never sample the completed-Q target.
    counts = row["visits"]
    peak = max(counts)
    weights = [exp(log(n / peak) / temperature) if n else 0. for n in counts]
    total = sum(weights)
    probabilities = [x / total for x in weights]
    row.update(greedy_action=row["action"], behavior_pi=probabilities,
               action=int(rng.choice(len(counts), p=probabilities)))


def choose_branch(rows, rng):
    """Uniform over eligible decisions, then uniform over matching alternatives."""
    options = []
    for step, row in enumerate(rows):
        if not row["applied"]:
            continue
        a = row["action"]
        accel, side = ACTION_ORDER[a]
        alternatives = [i for i, (v, direction) in enumerate(ACTION_ORDER)
                        if v == accel and bool(side) != bool(direction)
                        and row["legal"][i] and row["visits"][i] > 0
                        and not row["root_stats"][str(i)]["rejected"]]
        if alternatives:
            options.append((step, row["elapsed_s"], row["fingerprint"], a, alternatives))
    if not options:
        return None
    step, elapsed, fingerprint, original, alternatives = options[int(rng.integers(len(options)))]
    return dict(step=step, elapsed_s=elapsed, fingerprint=fingerprint,
                original=original, alternative=int(rng.choice(alternatives)),
                eligible_roots=len(options))


def restore_branch(live, contract, job):
    branch = job["branch"]
    source = Path(branch["source"])
    if sha256(source) != branch["sha256"]:
        raise RuntimeError("Source trajectory changed")
    with source.open() as stream:
        for step, row in enumerate(map(json.loads, stream)):
            if not row["applied"]:
                break
            if step == branch["step"]:
                state = capture(live.env, contract)
                a = branch["alternative"]
                if (state.fingerprint != row["fingerprint"] or state.fingerprint != branch["fingerprint"]
                        or list(state.legal) != row["legal"] or list(state.obs) != row["obs"]
                        or not state.legal[a] or not row["visits"][a] or row["root_stats"][str(a)]["rejected"]
                        or row["action"] != branch["original"] or row["elapsed_s"] != branch["elapsed_s"]):
                    raise RuntimeError("Branch point mismatch")
                return
            count, terminal = advance_macro(live, ACTION_ORDER[row["action"]])
            if count != row["advanced"] or adjudicate(live.env, terminal, contract) is not None:
                raise RuntimeError("Branch prefix diverged")
    raise RuntimeError("Missing branch point")


def collect_branches(job, folder, paths, environments, run_episode=None):
    branches, records = [], []
    for path in paths:
        seed = int(path.name)
        rng = default_rng([job["training_seed"], job["round"], seed, 3])
        if rng.random() >= job["branch_probability"]:
            continue
        parent = json.loads((path / "summary.json").read_text())
        if parent["outcome"] is None:
            continue
        source = path / "decisions.jsonl"
        with source.open() as stream:
            branch = choose_branch(map(json.loads, stream), rng)
        if branch is None:
            continue
        branch.update(source=str(source.resolve()), sha256=sha256(source))
        base = json.loads(path.with_suffix(".json").read_text())
        location = folder / "branches" / path.name
        atomic_json(location.with_suffix(".json"), dict(base, branch=branch, branch_probability=0.))
        branches.append(location)
        records.append(dict(seed=seed, branch=branch, original_status=parent["disposition"],
                            original_time_s=parent["duration_s"]))
    with ThreadPoolExecutor(max_workers=environments) as executor:
        list(executor.map(run_episode or launch, branches))
    for record, path in zip(records, branches):
        result = json.loads((path / "summary.json").read_text())
        record.update(branch_status=result["disposition"], branch_time_s=result["duration_s"],
                      branch_metrics=result["metrics"])
    atomic_json(folder / "branches.json", dict(main_episodes=len(paths), pairs=records))
    return branches


def drive(live, folder, contract, job, settings, stream, steps):
    env = live.env
    runtime = env.j2_world.runtime
    namespace = env.controllers[EGO].execution._episode_id
    expert = job["stage"] == "expert"
    teacher = teacher_actions(Path(job["expert"]) / str(job["seed"]), runtime) if expert else None
    writers = episode_writers(folder)
    limit = job.get("wall_seconds")
    deadline = perf_counter() + limit if limit is not None else None
    # Subsequent roots are checked at the end of the preceding macro, just like branch leaves.
    outcome = adjudicate(env, None, contract)
    noise = training_noise(job) if outcome is None else None
    service = nullcontext() if expert or outcome else inference(job["checkpoint"], settings, contract, deadline)
    previous = terminal = None
    branch = job.get("branch")
    elapsed = round(branch["elapsed_s"] / DT) if branch else 0
    forced = bool(branch)
    sampler = None
    if job["stage"] == "collect" and job.get("visit_temperature"):
        rng = default_rng([job["training_seed"], job["round"], job["seed"], 2, int(forced)])
        sampler = partial(sample_visits, temperature=job["visit_temperature"], rng=rng)
    times = []
    status = "interrupted"
    try:
        with service as model:
            while outcome is None:
                start = perf_counter()
                if deadline is not None and start >= deadline:
                    raise ForkDeadline("Episode deadline")
                state = capture(env, contract)
                if forced:
                    row = dict(action=branch["alternative"], forced_branch=True, pi=None)
                    forced = False
                elif expert:
                    source = next(teacher, None)
                    if not source or source["step"] != env.active_steps[EGO]:
                        raise ValueError("Missing V3-B macro action")
                    index = ACTION_ORDER.index(tuple(source["selected"]))
                    verified = (source.get("backup_safety") or {}).get("selected_status") == FEASIBLE
                    row = dict(action=index, verified=verified, pi=None)
                else:
                    branches = Branches(live, folder, writers, model, contract)
                    row, previous = plan(state, previous, settings, branches, deadline, noise, sampler)
                row.update(elapsed_s=elapsed * DT, obs=state.obs, legal=state.legal,
                           fingerprint=state.fingerprint, applied=False)
                if row["action"] is None:
                    if row.get("dead_end"):
                        outcome = Outcome("DeadEnd", False, False)
                        row["boundary_outcome"] = asdict(outcome)
                    else:
                        status = "no_valid_action"
                    jsonl(stream, row)
                    break
                if not state.legal[row["action"]]:
                    raise RuntimeError("Selected illegal action")
                action = ACTION_ORDER[row["action"]]
                if deadline is not None and perf_counter() >= deadline:
                    raise ForkDeadline("Episode deadline")

                def submitted(ego_id):
                    if ego_id == EGO and not row["applied"]:
                        row.update(applied=True, submitted_wall_s=perf_counter() - start)

                env._action_submitted = submitted
                try:
                    count, terminal = advance_macro(
                        live, action, write_step=lambda r: jsonl(steps, normalize_ids(r, namespace)))
                finally:
                    env._action_submitted = None
                if expert and terminal != source["terminal"]:
                    raise ValueError("Teacher replay diverged at terminal")
                elapsed += count
                if row["applied"]:
                    times.append(row["submitted_wall_s"])
                outcome = adjudicate(env, terminal, contract)
                row.update(selected=action, advanced=count, terminal=terminal)
                if outcome and terminal is None:
                    row["boundary_outcome"] = asdict(outcome)
                jsonl(stream, row)
            if outcome:
                status = outcome.reason
                if expert:
                    verify_teacher_end(teacher, env, outcome, terminal)
    except ForkDeadline:
        status = "computation_cutoff"
    finally:
        if teacher:
            teacher.close()
    return dict(outcome=asdict(outcome) if outcome else None, disposition=status, duration_s=elapsed * DT,
                latency=latency(times))


def episode(job, folder):
    contract = contract_for(job["contract"])
    settings = SearchConfig(**job["search"]) if job.get("search") else None
    if settings and sha256(Path(job["checkpoint"])) != job["parent_hash"]:
        raise ValueError("Network changed during collection")
    folder.mkdir(parents=True, exist_ok=False)
    live = make_worker(checked_input(job), job["entry"]["route_sha256"], job["binary"], folder / "live",
                       lateral_recovery=True, libsumo=True)
    try:
        live.reset()
        if "branch" in job:
            if job["stage"] != "collect":
                raise ValueError("Branches are training-only")
            restore_branch(live, contract, job)
        initial = sample(live.env)
        with (folder / "steps.jsonl").open("x") as steps, (folder / "decisions.jsonl").open("x") as stream:
            result = drive(live, folder, contract, job, settings, stream, steps)
        result.update(stage=job["stage"], version=contract.version, seed=job["seed"],
                      parent_hash=job.get("parent_hash"), c=settings.c if settings else None,
                      runtime=live.env.j2_world.runtime,
                      metrics=episode_metrics(folder / "steps.jsonl", initial))
        if "branch" in job:
            result["branch"] = job["branch"]
        atomic_json(folder / "summary.json", result)
    finally:
        live.env.close()


def paired_native(rows, native, entry):
    """Compare only identical traffic inputs. TTC here is current-lane leader only."""
    pairs = []
    for row in rows:
        seed = row["seed"]
        folder = native / str(seed)
        baseline = json.loads((folder / "summary.json").read_text())
        if (baseline["mode"] != "Native" or baseline["seed"] != seed or any(
                baseline["runtime"][k] != entry[str(seed)][k] for k in ("route_sha256", "config_sha256"))):
            raise ValueError("Native baseline traffic mismatch")
        with gzip.open(folder / "trajectory.jsonl.gz", "rt") as stream:
            ttc = [p["ttc_s"] for line in stream for p in
                   json.loads(line)["lanes"].get("current", {}).get("front") or () if p["ttc_s"] is not None]
        arrived = bool(row["outcome"] and row["outcome"]["arrived"])
        native_arrived = baseline["terminal_reason"] == "Arrived"
        pairs.append(dict(seed=seed, arrived=arrived, native_arrived=native_arrived,
                          disposition=row["disposition"], native_disposition=baseline["terminal_reason"],
                          collision=row["metrics"]["collision_frames"] > 0,
                          native_collision=baseline["terminal_reason"] == "Collision",
                          ttc_min_s=row["metrics"]["min_current_front_ttc_s"],
                          native_ttc_min_s=min(ttc, default=None),
                          travel_delta_s=(row["duration_s"] - baseline["duration_s"]
                                          if arrived and native_arrived else None)))
    return pairs


def launch(folder):
    subprocess.run([sys.executable, "-B", "-m", "src.j2_mcts_v4", "--episode", str(folder),
                    "--replay-backend", "fork"], check=True)


def decision_metrics(decisions, config):
    """Summarize new paths only. Root visits and coverage include inherited work."""
    depths, selected = Counter(), Counter()
    maxima = []
    searches = steps = at_limit = lateral = visited = 0
    coverage = 0.
    times = []
    for row in decisions:
        times.append(row["submitted_wall_s"])
        if config is None:
            continue
        searches += row["completed"]
        steps += row["microsteps"]
        at_limit += row["completed"] == config["searches"]
        if row.get("depths"):
            depths.update({int(k): v for k, v in row["depths"].items()})
            maxima.append(max(map(int, row["depths"])))
        selected.update({int(k): v for k, v in row.get("selected_depths", {}).items()})
        coverage += row.get("coverage", 0.)
        edges = [edge for i, edge in row.get("root_stats", {}).items() if ACTION_ORDER[int(i)][1]]
        if edges:
            lateral += 1
            visited += any(edge["n"] for edge in edges)

    if config is None:
        return dict(latency=latency(times))
    count = len(times)

    def mean_depth(hist):
        return sum(k * v for k, v in hist.items()) / sum(hist.values()) if hist else None

    return dict(latency=latency(times), mean_completed_searches=searches / count if count else None,
                mean_microsteps=steps / count if count else None,
                reached_search_limit_fraction=at_limit / count if count else None,
                depth_histogram=dict(depths), mean_depth=mean_depth(depths),
                max_depth=max(maxima, default=None), decisions_with_paths=len(maxima),
                mean_max_depth=sum(maxima) / len(maxima) if maxima else None,
                beyond_12_fraction=sum(k > 12 for k in maxima) / count if count else None,
                reached_depth_limit_fraction=sum(k == config["max_depth"] for k in maxima) / count if count else None,
                selected_depth_histogram=dict(selected), mean_selected_depth=mean_depth(selected),
                mean_root_coverage=coverage / count if count else None,
                lateral_legal_roots=lateral, lateral_visited_roots=visited,
                lateral_visit_fraction=visited / lateral if lateral else None)


def collect(base, folder, seeds, index, environments, native=None, run_episode=None):
    folder.mkdir(parents=True, exist_ok=False)
    episodes = []
    for seed in seeds:
        location = folder / str(seed)
        episodes.append(location)
        atomic_json(location.with_suffix(".json"), dict(base, seed=seed, entry=index["files"][str(seed)]))
    start = perf_counter()
    # The orchestrator never forks a SUMO state. Each exec'd episode has a single-threaded parent.
    with ThreadPoolExecutor(max_workers=environments) as executor:
        list(executor.map(run_episode or launch, episodes))
    wall = perf_counter() - start
    rows = [json.loads((p / "summary.json").read_text()) for p in episodes]
    def applied():
        for path in episodes:
            with (path / "decisions.jsonl").open() as stream:
                yield from (row for row in map(json.loads, stream) if row["applied"])

    metrics = decision_metrics(applied(), base.get("search"))
    complete = sum(r["outcome"] is not None for r in rows)
    arrived = sum(bool(r["outcome"] and r["outcome"]["arrived"]) for r in rows)
    collisions = sum(r["metrics"]["collision_frames"] > 0 for r in rows)
    report = dict(seeds=seeds, episodes=len(rows), complete=complete, arrived=arrived,
                  dead_end_episodes=sum(r["disposition"] == "DeadEnd" for r in rows),
                  arrival_rate=arrived/len(rows), collisions=collisions, collision_rate=collisions/len(rows),
                  dispositions={r["seed"]: r["disposition"] for r in rows},
                  wall_s=wall, complete_per_hour=complete * 3600 / wall, **metrics)
    if "search" in base:
        report.update(search=base["search"], parent_hash=base["parent_hash"])
    if native:
        report["paired"] = paired_native(rows, native, index["files"])
    atomic_json(folder / "results.json", report)
    return episodes


def training_schedule(seeds, rounds, per_round, seed):
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Positive round count required")
    if not seeds:
        raise ValueError("A training seed pool is required")
    if per_round is None:
        return [seeds] * rounds
    if type(per_round) is not int or per_round < 1 or len(seeds) % per_round:
        raise ValueError("episodes_per_round must evenly divide the training seed pool")
    rng = default_rng(seed)
    schedule = []
    while len(schedule) < rounds:
        cycle = rng.permutation(seeds).tolist()
        schedule.extend(cycle[i:i+per_round] for i in range(0, len(cycle), per_round))
    return schedule[:rounds]


def development_config(spec):
    dev = spec["validation"]
    every, seeds = dev["every"], dev["seeds"]
    if type(every) is not int or not 1 <= every <= spec["rounds"]:
        raise ValueError("Invalid validation interval")
    path = Path(dev.get("traffic_index", spec["traffic_index"]))
    index = json.loads(path.read_text())
    if (index["tier"] != "Medium" or not seeds or len(set(seeds)) != len(seeds)
            or set(seeds).intersection(spec["seeds"]) or set(seeds).intersection(FORMAL_SEEDS)
            or any(type(s) is not int or s < 0 or str(s) not in index["files"] for s in seeds)):
        raise ValueError("Validation needs distinct archived seeds outside training and formal evaluation")
    return dict(every=every, seeds=seeds, traffic=dev.get("traffic", spec["traffic"]),
                traffic_index=str(path), input_hash=sha256(path)), index


def comparison_arms(settings, comparison):
    baseline = asdict(settings)
    score = dict(baseline, root_mode="score")
    halving = dict(score, root_mode="halving")
    deep = dict(halving, verify_fraction=comparison["verify_fraction"])
    shrunk = dict(deep, q_shrinkage=comparison["q_shrinkage"])
    if not deep["verify_fraction"] or not shrunk["q_shrinkage"]:
        raise ValueError("D and E need positive verification and shrinkage settings")
    return {k: asdict(SearchConfig(**arm)) for k, arm in
            zip("ABCDE", (baseline, score, halving, deep, shrunk))}


def comparison_episode(path):
    result = json.loads((path / "summary.json").read_text())
    metrics = result["metrics"]
    window = []
    if result["disposition"] == "DeadEnd":
        with (path / "decisions.jsonl").open() as stream:
            for row in map(json.loads, stream):
                lead = result["duration_s"] - row["elapsed_s"]
                if row["applied"] and 3 <= lead <= 5:
                    valid = {i: e for i, e in row["root_stats"].items() if e["n"] and not e["rejected"]}
                    selected = valid[str(row["action"])]
                    window.append(dict(lead_s=lead, action=row["action"],
                                       max_depth=max(map(int, row["depths"]), default=0),
                                       selected_depth=max(map(int, row["selected_depths"]), default=0),
                                       q_rank=1 + sum(e["q"] > selected["q"] for e in valid.values())))
    return dict(seed=result["seed"], status=result["disposition"], duration_s=result["duration_s"],
                collision=bool(metrics["collision_frames"]), before_dead_end=window,
                **{k: metrics[k] for k in ("requested", "submitted", "physical_completed")})


def compare(job, spec, output, index):
    """All arms run on the first stratum before any arm enters the second."""
    seeds, split = spec["seeds"], spec["first_count"]
    records = {arm: {} for arm in spec["arms"]}
    for group, batch in enumerate((seeds[:split], seeds[split:]), 1):
        for arm, search in spec["arms"].items():
            base = dict(job, stage="evaluate", search=search)
            paths = collect(base, output / f"group-{group}" / arm, batch, index, 1)
            for path in paths:
                row = comparison_episode(path)
                records[arm][row["seed"]] = row
        report = {}
        for arm, rows in records.items():
            reference = records["A"]
            arrived = {s for s in rows if rows[s]["status"] == "Arrived"}
            baseline = {s for s in reference if reference[s]["status"] == "Arrived"}
            both = sorted(arrived & baseline)
            report[arm] = dict(episodes=list(rows.values()), arrivals=len(arrived),
                               recovered=sorted(arrived - baseline), regressed=sorted(baseline - arrived),
                               paired_seeds=both, paired_delta_s=mean(
                                   rows[s]["duration_s"] - reference[s]["duration_s"] for s in both
                               ) if both else None,
                               **{k: sum(row[k] for row in rows.values()) for k in
                                  ("requested", "submitted", "physical_completed", "collision")})
        atomic_json(output / f"through-group-{group}.json", report)


def run(spec, output, *, prepare_only=False):
    spec = configure(spec)
    stage = spec["stage"]
    resume = spec.get("resume_from")
    if resume and (stage != "iterate" or "probes" in spec):
        raise ValueError("Resume requires iteration without fixed probes")
    if stage not in ("expert", "iterate", "evaluate", "compare"):
        raise ValueError("Unknown V4 stage")
    contract = contract_for(spec["contract"])
    index_file = Path(spec["traffic_index"])
    index = json.loads(index_file.read_text())
    seeds = spec["seeds"]
    if (index["tier"] != "Medium" or not seeds or len(seeds) != len(set(seeds))
            or any(type(s) is not int or str(s) not in index["files"] for s in seeds)
            or spec["environments"] < 1):
        raise ValueError("Use distinct, archived Medium traffic seeds and positive environment count")
    if any(s in FORMAL_SEEDS for s in seeds) and (
            stage != "evaluate" or seeds != list(FORMAL_SEEDS) or spec.get("wall_seconds") is not None):
        raise ValueError("The frozen First holdout is only for full evaluation")
    if spec.get("wall_seconds") is not None and not 0 < spec["wall_seconds"] < float("inf"):
        raise ValueError("Invalid episode deadline")
    job = dict(stage=stage, traffic=spec["traffic"], binary=spec["binary"],
               contract=spec["contract"], wall_seconds=spec.get("wall_seconds"))
    fit_config = FitConfig(**spec["fit"]) if stage in ("expert", "iterate") else None
    if stage == "iterate":
        options = exploration_options(spec)
        spec = dict(spec, **options)
        job.update(options)
        if spec["search"].get("root_mode", "puct") == "puct":
            noise = asdict(RootNoise(**spec.get("root_noise", {})))
        else:
            noise = spec.get("root_noise", {"gumbel_scale": 1.})
            if (set(noise) != {"gumbel_scale"} or not isfinite(noise["gumbel_scale"])
                    or noise["gumbel_scale"] < 0):
                raise ValueError("Score-based iteration requires nonnegative Gumbel scale only")
        replay_options = {k: spec[k] for k in ("replay_round_decay", "policy_window_rounds") if k in spec}
        if "replay_volume" in spec:
            if "replay_rounds" in spec or fit_config.epochs != 1:
                raise ValueError("replay_volume requires fit.epochs=1 and no replay_rounds")
            replay = ReplayWindow(volume=spec["replay_volume"], **replay_options)
        else:
            replay = ReplayWindow(spec.get("replay_rounds", 10), **replay_options)
            spec = dict(spec, replay_rounds=replay.history.maxlen)
        if type(fit_config.seed) is not int or fit_config.seed < 0 or min(seeds) < 0:
            raise ValueError("Training and traffic seeds must be nonnegative integers")
        schedule = training_schedule(seeds, spec["rounds"], spec.get("episodes_per_round"), fit_config.seed)
        spec = dict(spec, root_noise=noise, seed_schedule=schedule,
                    replay_round_decay=replay.replay_round_decay, policy_window_rounds=replay.policy_window_rounds)
        probes = None
        if "probes" in spec:
            probes = FixedProbes(spec["probes"], contract)
            spec["probes_hash"] = sha256(spec["probes"])
        dev = None
        if "validation" in spec:
            dev, dev_index = development_config(spec)
            spec["validation"] = dev
        job.update(root_noise=spec["root_noise"], training_seed=fit_config.seed)
    elif "root_noise" in spec:
        raise ValueError("Root noise is only supported during policy iteration")
    elif {"replay_round_decay", "policy_window_rounds"} & spec.keys():
        raise ValueError("replay_round_decay and policy_window_rounds require the iterate stage")
    elif {"visit_temperature", "branch_probability", "replay_rounds", "replay_volume", "episodes_per_round", "validation", "probes"} & spec.keys():
        raise ValueError("Replay, training schedule and validation require policy iteration")
    if stage == "expert":
        job["expert"] = spec["expert"]
    else:
        settings = SearchConfig(**spec["search"])
        checkpoint = Path(spec["checkpoint"])
        job.update(checkpoint=str(checkpoint), parent_hash=sha256(checkpoint), search=asdict(settings))
        if spec.get("checkpoint_hash", job["parent_hash"]) != job["parent_hash"]:
            raise ValueError("Initial checkpoint_hash mismatch")
        spec = dict(spec, checkpoint_hash=job["parent_hash"], search=asdict(settings))
        if stage == "compare":
            if (type(spec["first_count"]) is not int or not 0 < spec["first_count"] < len(seeds)
                    or spec["environments"] != 1 or settings.root_mode != "puct"
                    or settings.policy_target != "visits"):
                raise ValueError("Comparison needs a PUCT baseline, one environment and two seed groups")
            spec = dict(spec, arms=comparison_arms(settings, spec["comparison"]))
        if stage == "evaluate":
            if (settings.searches, settings.microsteps) != (EVALUATION_SEARCHES[0], EVALUATION_MICROSTEPS):
                raise ValueError("Evaluation starts at 128 searches with 1,200 microsteps per decision")
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                         text=True, capture_output=True)
    manifest = dict(spec=spec, version=contract.version,
                obs_dim=contract.obs_dim, input_hash=sha256(index_file), source_commit=git.stdout.strip() or None,
                source_hashes=evaluation_fingerprint(), actions=ACTION_ORDER)
    start = 0
    if resume:
        previous = Path(resume)
        old = json.loads((previous / "manifest.json").read_text())
        start = old["spec"]["rounds"]
        expected = dict(spec, rounds=start, seed_schedule=schedule[:start])
        expected.pop("resume_from")
        if (start >= len(schedule) or old["spec"] != expected or any(
                old[key] != manifest[key] for key in ("version", "input_hash", "source_hashes"))):
            raise ValueError("Continuation must extend the original schedule unchanged")
        last = previous / f"round-{start}" / "update"
        checkpoint = last / "model.pt"
        replay.restore(last / "replay.pt", sha256(checkpoint), start, contract.version, settings.c)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "manifest.json", manifest)
    if prepare_only:
        return
    if stage == "compare":
        compare(job, spec, output, index)
    elif stage == "expert":
        paths = collect(job, output / "expert", seeds, index, spec["environments"])
        fit(paths, output / "initial", contract, fit_config)
    elif stage == "iterate":
        started = perf_counter()
        round_times = []
        with TrainingSchedule(spec, launch) as tasks:
            for step, round_seeds in enumerate(schedule[start:], start + 1):
                tasks.check()
                folder = output / f"round-{step}"
                job.update(stage="collect", round=step, checkpoint=str(checkpoint), parent_hash=sha256(checkpoint))
                collect_start = perf_counter()
                paths = collect(job, folder, round_seeds, index, spec["environments"], None, tasks.episode)
                if job["branch_probability"]:
                    paths = paths + collect_branches(job, folder, paths, spec["environments"], tasks.episode)
                tasks.check()
                fit_start = perf_counter()
                checkpoint = fit(paths, folder / "update", contract, fit_config,
                                 gradient_steps=spec["gradient_steps"],
                                 parent=checkpoint, c=settings.c, replay=replay, probes=probes)
                if step == len(schedule) and settings.lc_rollout_macros:
                    replay.save(folder / "update" / "replay.pt", sha256(checkpoint))
                timing = dict(round=step, main_episodes=len(round_seeds),
                              collect_s=fit_start - collect_start, fit_and_save_s=perf_counter() - fit_start,
                              cumulative_updates=replay.total_updates)
                round_times.append(timing)
                atomic_json(folder / "timing.json", timing)
                if dev is not None and step % dev["every"] == 0:
                    evaluation = dict(stage="evaluate", traffic=dev["traffic"], binary=job["binary"],
                                      contract=job["contract"], checkpoint=str(checkpoint),
                                      parent_hash=sha256(checkpoint), search=asdict(settings))
                    tasks.validate(collect, evaluation, folder / "validation", dev["seeds"], dev_index)
        atomic_json(output / "timing.json", dict(wall_s=perf_counter() - started,
                                                 async_validation=spec["async_validation"],
                                                 rounds=round_times, validation=tasks.validation_times,
                                                 cumulative_updates=replay.total_updates))
    else:
        evaluate(collect, launch, job, spec, output, index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--config", type=Path, help="V4 JSON specification")
    choices.add_argument("--episode", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help="New directory for run artifacts")
    parser.add_argument("--replay-backend", choices=["fork"], help=argparse.SUPPRESS)
    parser.add_argument("--prepare-only", action="store_true", help="Write and validate the manifest without collection")
    args = parser.parse_args()
    if args.episode:
        if args.replay_backend != "fork":
            parser.error("Episode entry requires Fork/COW")
        episode(json.loads(args.episode.with_suffix(".json").read_text()), args.episode)
    else:
        if args.output is None:
            parser.error("Specify a new --output directory")
        run(json.loads(args.config.read_text()), args.output, prepare_only=args.prepare_only)


if __name__ == "__main__":
    main()
