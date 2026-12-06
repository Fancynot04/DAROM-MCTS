"""Check isolated reset replay and SUMO state restoration on archived J2 decisions."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import perf_counter

from src.envs.j2_driving_samples import EGO, sample
from src.envs.j2_learning import J2Collector
from src.experiment_tracking import sha256
from src.j2_counterfactual import (
    actor_frame, capture_prestate, digest, normalize_ids, read_jsonl, read_prefix,
    replay_prefix, terminal_outcome, write_json,
)
from src.j2_implicit_reward import J2ImplicitRewardEnv


MAX_STEPS = 60
TOLERANCES = dict(physical=1e-6, observation=1e-5, time=1e-9, reward=1e-8)
CASES = (
    ("following", 22001, 50, (-4., 0.)),
    ("moving", 22001, 280, (-2., 5.)),
    ("connection", 22001, 405, (-4., 0.)),
    ("exit_terminal", 22032, 980, (-4., -5.)),
)


def modes(conn):
    vehicle = conn.vehicle
    return (vehicle.getSpeedMode(EGO), vehicle.getLaneChangeMode(EGO), vehicle.getMaxSpeedLat(EGO))


def executor(env):
    return env.controllers[EGO].execution


def normalize(env, data):
    return normalize_ids(data, executor(env)._episode_id)


def prestate(env):
    return capture_prestate(env, env.decision_frame(), sample(env))


def read_frame(env):
    conn = env.world.conn
    vehicle, sim = conn.vehicle, conn.simulation
    ids = sorted(vehicle.getIDList())
    frame = sample(env)
    frame["modes"] = modes(conn) if EGO in ids else None
    frame["control"] = normalize(env, actor_frame(env.decision_frame())) if not env.terminations[EGO] else None
    frame["lateral_state"] = normalize(env, asdict(env.control_state(EGO))) if EGO in ids else None
    frame["vehicles_all"] = {
        v: dict(lane=vehicle.getLaneID(v), xy=vehicle.getPosition(v), speed=vehicle.getSpeed(v),
                offset=vehicle.getLateralLanePosition(v), lateral_speed=vehicle.getLateralSpeed(v))
        for v in ids
    }
    frame["events_sumo"] = {
        name: sorted(getattr(sim, getter)()) for name, getter in (
            ("departed", "getDepartedIDList"), ("arrived", "getArrivedIDList"),
            ("collision", "getCollidingVehiclesIDList"), ("emergency_stop", "getEmergencyStoppingVehiclesIDList"),
            ("teleport_start", "getStartingTeleportIDList"), ("teleport_end", "getEndingTeleportIDList"),
        )
    }
    frame["pending"] = sorted(set(sim.getPendingVehicles()))
    return frame


def drive_step(collector, action):
    env = collector.env
    frame = env.decision_frame()
    result = collector.step(frame, action)
    terminal = terminal_outcome(result, frame)
    row = read_frame(env)
    row.update(action=action, advanced=result.advanced, terminal=terminal, reward=result.reward,
               command=(result.info["control_trace"] or {}).get("commanded_acceleration_mps2"),
               intent=normalize(env, result.info["lateral_control_intent"]),
               execution_events=normalize(env, result.info["lateral_control_events"]))
    return row


def drive(collector, actions):
    start = perf_counter()
    rows = []
    for action in actions:
        row = drive_step(collector, action)
        rows.append(row)
        if row["terminal"]:
            break
    return dict(rows=rows, suffix_seconds=perf_counter() - start)


def evaluate_difference(left, right, *, first_tick=1):
    """Compare every observable in matched rows and retain representative discrepancies."""
    report = dict(first=None, first_event=None, first_per_field={}, max_delta={}, mismatches=0,
                  left_rows=len(left), right_rows=len(right))
    events = {"intent", "execution_events", "events_sumo", "terminal", "advanced",
              "departed", "arrived", "collision", "emergency_stop", "teleports"}

    def note(path, a, b):
        item = dict(tick=tick, time_s=a_row.get("time"), path=".".join(map(str, path)), left=a, right=b)
        report["mismatches"] += 1
        if report["first"] is None:
            report["first"] = item
        if report["first_event"] is None and events.intersection(path):
            report["first_event"] = item
        field = path[2] if len(path) > 2 and path[0] == "vehicles_all" else path[0] if path else "row"
        if field not in report["first_per_field"]:
            report["first_per_field"][field] = item

    def compare(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(a.keys() | b.keys(), key=str):
                if key not in a or key not in b:
                    note((*path, key), "present" if key in a else "absent", "present" if key in b else "absent")
                else:
                    compare(a[key], b[key], (*path, key))
        elif isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
            if len(a) != len(b):
                note((*path, "length"), len(a), len(b))
            for idx, (i, j) in enumerate(zip(a, b)):
                compare(i, j, (*path, idx))
        elif type(a) is float and type(b) is float:
            if set(path) & {"time", "action_time", "simulation_time", "effective_time", "issue_time",
                            "nominal_deadline", "last_motion_time", "next_switch", "depart_time"}:
                kind = "time"
            elif "actor" in path or "critic" in path:
                kind = "observation"
            elif "reward" in path:
                kind = "reward"
            else:
                kind = "physical"
            delta = abs(a - b)
            group = (str(path[2]) if len(path) > 2 and path[0] == "vehicles_all" else
                     str(path[1]) if len(path) > 1 and path[0] == "ego" else
                     str(path[0]) if path else kind)
            report["max_delta"][group] = max(delta, report["max_delta"].get(group, 0.))
            if delta > TOLERANCES[kind]:
                note(path, a, b)
        elif a != b:
            note(path, a, b)

    for tick, (a_row, b_row) in enumerate(zip(left, right), first_tick):
        compare(a_row, b_row, ())
    if len(left) != len(right):
        tick = first_tick + min(len(left), len(right))
        a_row = left[tick - first_tick] if len(left) > len(right) else right[tick - first_tick]
        note(("terminal", "trace_length"), len(left), len(right))
    report["match"] = report["mismatches"] == 0
    report["events_match"] = report["first_event"] is None
    return report


def evidence_frame(row):
    fields = ("time", "active_step", "ego", "lanes", "vehicles")
    return {key: row[key] for key in fields}


@contextmanager
def instance(case, binary, output):
    env = J2ImplicitRewardEnv(case["config"], binary, output, route_sha256=case["route_sha256"])
    if env.j2_world.runtime["config_sha256"] != case["config_sha256"] or env.j2_world.seed != case["seed"]:
        raise ValueError("Archived configuration hash or seed mismatch")
    env.j2_world.snapshot_diagnostics = True
    try:
        yield J2Collector(env)
    finally:
        env.close()
        env.j2_world.close()


def seek(collector, prefix):
    start = perf_counter()
    signature, terminal = replay_prefix(collector, prefix)
    if terminal:
        raise RuntimeError(f"Archived prefix terminated before its branch point: {terminal}")
    return dict(replay_seconds=perf_counter() - start, prefix_hash=signature,
                prestate_hash=digest(prestate(collector.env)))


def copy_branch_state(source, target):
    """Copy the J2 wrapper and pending transition, rebinding every SUMO handle."""
    origin, branch = source.env, target.env
    world = branch.j2_world
    if origin.world.conn is world.conn:
        raise RuntimeError("Snapshot target must have a separate TraCI connection")
    state, pending = deepcopy(
        (vars(origin), source.pending), {id(origin.world): world, id(origin.world.conn): world.conn},
    )
    command = world.runtime["command"]
    world.runtime.update(origin.world.runtime, command=command)
    branch.__dict__.update(state)
    target.pending = pending
    if branch.controllers[EGO].conn is not world.conn or (pending and pending.frame is None):
        raise RuntimeError("Invalid restored branch binding")


def restore(source, target, state_file):
    start = perf_counter()
    conn = target.env.j2_world.conn
    conn.simulation.loadState(str(state_file))
    time_s = conn.simulation.getTime()
    raw = modes(conn)
    expected = modes(source.env.world.conn)
    if raw[0] != expected[0]:
        conn.vehicle.setSpeedMode(EGO, expected[0])
    if raw[1] != expected[1]:
        conn.vehicle.setLaneChangeMode(EGO, expected[1])
    if raw[2] != expected[2]:
        conn.vehicle.setMaxSpeedLat(EGO, expected[2])
    copy_branch_state(source, target)
    conn_modes = modes(conn)
    if conn_modes != expected or abs(source.env.world.conn.simulation.getTime() - time_s) > TOLERANCES["time"]:
        raise RuntimeError(f"Incorrect restored time or Ego configuration: {time_s}, {conn_modes}")
    return dict(restore_seconds=perf_counter() - start, time=time_s, raw_modes=raw, modes=conn_modes)


def archive_package(args, seed, step, index):
    directory = args.history / str(seed)
    entries = index["files"][str(seed)]
    config = args.traffic / "inputs" / "medium" / str(seed) / "episode.sumocfg"
    summary = json.loads((directory / "summary.json").read_text())
    if (summary["runtime"]["input_route_sha256"] != entries["route_sha256"] or
            summary["evaluation_seed"] != seed or
            summary["evaluation_termination_version"] != J2ImplicitRewardEnv.termination_version or
            summary["evaluation_max_active_steps"] != 2500):
        raise ValueError("History and branch termination or traffic protocol differ")
    source = directory / "steps.jsonl"
    rows = read_jsonl(source)
    end = min(len(rows), step + MAX_STEPS)
    actions = read_prefix(source, end - int(rows[end - 1]["pre_step_terminal"]))
    if end > len(actions):
        raw = rows[end - 1]["raw_action"]
        if rows[end - 1]["agent_step"] != len(actions) or not rows[end - 1]["pre_step_terminal"]:
            raise ValueError("Expected the recorded action at pre-step termination")
        actions.append(tuple(float(v) for v in raw))
    archive, = (directory / "driving").glob("episode-*")
    historical = read_jsonl(archive / "trajectory.jsonl.gz")
    return dict(config=config, seed=seed, **entries), actions[:step], actions[step:], historical, summary


def run_case(args, name, seed, step, variant, index):
    case, prefix, b, historical, summary = archive_package(args, seed, step, index)
    if len(b) < 5:
        raise ValueError("The branch point has fewer than five archived actions")
    archived_actions = len(b)
    # When the historical episode ended earlier than this runtime, continue
    # both implementations with an explicit, identical diagnostic suffix.
    b += [(2., 0.)] * (MAX_STEPS - archived_actions)
    a = [variant] + [(variant[0], 0.)] * 4 + b[5:]
    root = args.output / name
    root.mkdir()
    paths = dict()
    comparisons = dict()
    report = dict(seed=seed, step=step, comparisons=comparisons, paths=paths, input={**case, "config": str(case["config"])},
                  history_terminal=summary["terminal_reason"], archived_suffix_actions=archived_actions,
                  commands=dict(A=a, B=b))
    snapshot = root / "root.xml.gz"

    with instance(case, args.sumo_binary, root / "original") as original:
        # This branch is created once, using the uninterrupted history. It provides B and
        # the snapshot donor without making any changes to a real driving session.
        paths["original"] = seek(original, prefix)
        env = original.env
        before = prestate(env)
        state_frame = read_frame(env)
        report["before"] = dict(time=state_frame["time"], ego=state_frame["ego"],
                                controller=before["controller"], expected_modes=modes(env.world.conn),
                                command=env.j2_world.runtime["command"], runtime=env.j2_world.runtime)
        saved_start = perf_counter()
        env.world.conn.simulation.saveState(str(snapshot))
        report["snapshot"] = dict(seconds=perf_counter() - saved_start, bytes=snapshot.stat().st_size,
                                  sha256=sha256(snapshot))
        with instance(case, args.sumo_binary, root / "snapshot-sequence") as current:
            with instance(case, args.sumo_binary, root / "snapshot-direct") as direct:
                for label, worker in (("sequence", current), ("direct", direct)):
                    started = perf_counter()
                    worker.env.j2_world.start()
                    paths[label] = dict(start_seconds=perf_counter() - started)
                for label, worker, actions in (("snap_A", current, a), ("snap_A_then_B", current, b),
                                               ("snap_B_direct", direct, b)):
                    try:
                        paths[label] = restore(original, worker, snapshot)
                        loaded = read_frame(worker.env)
                        comparisons[f"{label}_root"] = evaluate_difference(
                            [evidence_frame(state_frame)], [evidence_frame(loaded)], first_tick=0,
                        )
                        loaded_prestate = prestate(worker.env)
                        comparisons[f"{label}_prestate"] = evaluate_difference([before], [loaded_prestate], first_tick=0)
                        paths[label]["load_boundary"] = dict(before=state_frame["events_sumo"], after=loaded["events_sumo"],
                                                            pending_before=state_frame["pending"], pending_after=loaded["pending"])
                        paths[label].update(drive(worker, actions))
                    except Exception as exc:
                        paths.setdefault(label, {})["error"] = f"{type(exc).__name__}: {exc}"
        paths["original"].update(drive(original, b))

    # Full replay deliberately opens a fresh process for each action suffix.
    for label, actions in (("replay_A", a), ("replay_A_then_B", b), ("replay_B_direct", b)):
        with instance(case, args.sumo_binary, root / label) as worker:
            paths[label] = seek(worker, prefix)
            paths[label].update(drive(worker, actions))

    with instance(case, args.sumo_binary, root / "reload") as worker:
        worker.env.j2_world.reload_on_reset = True
        paths["reload_A"] = seek(worker, prefix)
        conn = worker.env.world.conn
        paths["reload_A"].update(drive(worker, a))
        reused = J2Collector(worker.env)
        paths["reload_A_then_B"] = seek(reused, prefix)
        if reused.env.world.conn is not conn:
            raise RuntimeError("Reload test did not reuse the search connection")
        paths["reload_A_then_B"].update(drive(reused, b))

    for left, right in (("original", "replay_B_direct"), ("replay_A_then_B", "replay_B_direct"),
                        ("replay_A", "reload_A"), ("replay_B_direct", "reload_A_then_B"),
                        ("replay_A", "snap_A"), ("original", "snap_A_then_B"), ("original", "snap_B_direct"),
                        ("snap_A_then_B", "snap_B_direct")):
        if all("rows" in paths[key] for key in (left, right)):
            comparisons[f"{left}_vs_{right}"] = evaluate_difference(paths[left]["rows"], paths[right]["rows"])
    factual = paths["original"]["rows"]
    archived_steps = sum(row["advanced"] for row in factual[:archived_actions])
    archive = historical[step:step + 1 + archived_steps]
    keys = ("time", "road", "lane_id", "lane_position_m", "speed_mps", "lateral_position_m", "lateral_speed_mps")
    historical_ego = [dict(time=row["time"], **{k: row["ego"][k] for k in keys[1:]}) if row["ego"]
                      else dict(time=row["time"], absent=True) for row in archive]
    factual_ego = [dict(time=row["time"], **{k: row["ego"][k] for k in keys[1:]}) if row["ego"]
                   else dict(time=row["time"], absent=True) for row in [state_frame] + factual[:archived_actions]
                   if row.get("advanced", True)]
    comparisons["archive_ego_vs_original"] = evaluate_difference(historical_ego, factual_ego, first_tick=0)
    report["archive_ego"] = historical_ego
    with gzip.open(root / "trace.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, separators=(",", ":"))
    for path in paths.values():
        if "rows" in path:
            rows = path.pop("rows")
            path.update(steps=sum(r["advanced"] for r in rows), terminal=rows[-1]["terminal"],
                        departed=sum(len(r["events_sumo"]["departed"]) for r in rows),
                        end_ego=rows[-1]["ego"], connections=sorted({r["ego"]["road"] for r in rows
                                                                     if r["ego"] and r["ego"]["road"].startswith(":")}))
    write_json(root / "summary.json", report)
    return report


def isolation(args, index):
    name, seed, step, variant = CASES[1]
    case, prefix, future, _, _ = archive_package(args, seed, step, index)
    root = args.output / "isolation"
    root.mkdir()
    with instance(case, args.sumo_binary, root / "live") as live:
        live_path = seek(live, prefix)
        before = prestate(live.env)
        log_before = live.env.world.conn.simulation.getTime(), live.env.active_steps[EGO], executor(live.env).event_count
        with instance(case, args.sumo_binary, root / "independent-search") as branch:
            branch.env.j2_world.reload_on_reset = True
            search_path = seek(branch, prefix)
            if live.env.world.conn is branch.env.world.conn:
                raise RuntimeError("Search and live SUMO share a connection")
            search_path.update(drive(branch, [variant] + [(variant[0], 0.)] * 4 + future[5:]))
            retry = J2Collector(branch.env)
            retry_path = seek(retry, prefix)
            retry_path.update(drive(retry, future))
        after = prestate(live.env)
        log_after = live.env.world.conn.simulation.getTime(), live.env.active_steps[EGO], executor(live.env).event_count
        live_path.update(drive(live, future))
    with instance(case, args.sumo_binary, root / "control") as control:
        control_path = seek(control, prefix)
        control_path.update(drive(control, future))
    report = dict(seed=seed, step=step, before_after=evaluate_difference([before], [after], first_tick=0),
                  log_before=log_before, log_after=log_after, matched_logs=log_before == log_after,
                  live_vs_control=evaluate_difference(live_path["rows"], control_path["rows"]),
                  paths=dict(live=live_path, control=control_path, search=search_path, search_after_reload=retry_path))
    with gzip.open(root / "trace.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, separators=(",", ":"))
    for path in report["paths"].values():
        path["steps"] = sum(row["advanced"] for row in path.pop("rows"))
    write_json(root / "summary.json", report)
    return report


def lateral_sequences(args, index):
    _, seed, step, _ = CASES[1]
    case, prefix, _, _, _ = archive_package(args, seed, step, index)
    root = args.output / "lateral-sequences"
    root.mkdir()
    report = {}
    for name, intents in (("left_left", (5.,)), ("left_keep", (0.,)), ("left_right_right", (-5., -5.)),
                          ("left_right_left", (-5., 5.))):
        with instance(case, args.sumo_binary, root / name) as worker:
            entry = seek(worker, prefix)
            start = read_frame(worker.env)
            if start["lateral_state"]["physical_phase"] != "moving" or start["lateral_state"]["physical_request"]["direction"] != 1:
                raise RuntimeError("Expected the archived in-flight leftward maneuver")
            actions = [(0., raw) for raw in intents for raw in (raw, 0., 0., 0., 0.)] + [(0., 0.)] * 30
            entry.update(drive(worker, actions))
            rows = entry["rows"]
            entry["root"] = start["lateral_state"]
            entry["intents"] = [row["intent"] for row in rows if row["intent"] and row["intent"]["lateral_decision_due"]]
            entry["events"] = [event for row in rows for event in row["execution_events"]]
            with gzip.open(root / f"{name}.json.gz", "wt", encoding="utf-8") as stream:
                json.dump(entry, stream, allow_nan=False, separators=(",", ":"))
            entry.pop("rows")
            report[name] = entry
    write_json(root / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("traffic", "history", "sumo-binary", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--case", choices=[r[0] for r in CASES] + ["isolation", "lateral_sequences"])
    args = parser.parse_args()
    for attr in ("traffic", "history", "sumo_binary", "output"):
        setattr(args, attr, getattr(args, attr).resolve())
    index_file = args.traffic / "input-index.json"
    index = json.loads(index_file.read_text())
    if index["tier"] != "Medium" or index["eval_seeds"] != list(range(22001, 22051)):
        raise ValueError("Expected the archived First Medium holdout")
    args.output.mkdir(parents=True, exist_ok=False)
    chosen = [row for row in CASES if args.case is None or row[0] == args.case]
    planned = dict(cases=chosen, max_advanced_steps=MAX_STEPS, tolerances=TOLERANCES,
                   snapshot_rng=True, snapshot_precision=17, traffic_index_sha256=sha256(index_file),
                   history=str(args.history), binary=str(args.sumo_binary), binary_sha256=sha256(args.sumo_binary))
    write_json(args.output / "protocol.json", planned)
    output = {}
    for case in chosen:
        print(f"Validating {case[0]}", flush=True)
        output[case[0]] = run_case(args, *case, index)
    if args.case in (None, "isolation"):
        print("Validating search isolation", flush=True)
        output["isolation"] = isolation(args, index)
    if args.case in (None, "lateral_sequences"):
        print("Validating lateral request sequences", flush=True)
        output["lateral_sequences"] = lateral_sequences(args, index)
    write_json(args.output / "report.json", output)
    print(args.output / "report.json", flush=True)


if __name__ == "__main__":
    main()
