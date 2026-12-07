"""Reproduce a J2 decision and compare one LC intent with zero lateral intent."""

import argparse
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from src.envs.j2_driving_evaluation import DrivingEvaluation, front_leader
from src.envs.j2_driving_samples import EGO, _vehicle
from src.envs.j2_learning import J2Collector, J2LearningEnv
from src.experiment_tracking import sha256 as file_sha256
from src.j2_counterfactual_metrics import RouteStation, compare_window, delta


HORIZONS = (5, 10, 15, 20, 30)
DT = .1
REFERENCE = dict(name="gap_speed_reference_v1", cruise_mps=27., standstill_gap_m=4.,
                 headway_s=1.4, gap_gain_per_s=.45, speed_relaxation_s=.7,
                 min_acceleration_mps2=-4., max_acceleration_mps2=2.5)


def read_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return sha256(canonical(value)).hexdigest()


def normalize_ids(value, episode):
    """Only remove the executor's generated UUID namespace from native IDs."""
    if isinstance(value, dict):
        return {key: normalize_ids(item, episode) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [normalize_ids(item, episode) for item in value]
    if isinstance(value, str) and value.startswith(episode + ":"):
        return value[len(episode) + 1:]
    return value


def read_prefix(path, steps):
    actions = []
    for idx, row in enumerate(read_jsonl(path)[:steps]):
        if "raw_action" in row:
            step, action = row["agent_step"], row["raw_action"]
            if row["pre_step_terminal"]:
                raise ValueError(f"Prefix terminates before decision at step {step}")
        elif "action" in row:
            step, action = row["active_step"], row["action"]["raw"]
        elif {"step", "accel", "direction"} <= row.keys():
            step, action = row["step"], (row["accel"], 5 * row["direction"])
        else:
            raise ValueError(f"Unsupported action prefix at row {idx}")
        if step != idx or len(action) != 2 or not all(isfinite(x) for x in action):
            raise ValueError(f"Non-contiguous or invalid action prefix at row {idx}")
        actions.append(tuple(float(x) for x in action))
    if len(actions) != steps:
        raise ValueError(f"Need {steps} replay actions, got {len(actions)}")
    return actions


def reference_acceleration(env):
    """One fixed closed-loop policy for archived open-loop scripts."""
    vehicle = env.world.conn.vehicle
    speed = vehicle.getSpeed(EGO)
    target = min(vehicle.getAllowedSpeed(EGO), REFERENCE["cruise_mps"])
    leader = vehicle.getLeader(EGO, 100.)
    if leader and leader[0]:
        net_gap = leader[1] + vehicle.getMinGap(EGO)
        desired_gap = REFERENCE["standstill_gap_m"] + REFERENCE["headway_s"] * speed
        following_target = vehicle.getSpeed(leader[0]) + REFERENCE["gap_gain_per_s"] * (net_gap - desired_gap)
        target = min(target, following_target)
    command = (max(0., target) - speed) / REFERENCE["speed_relaxation_s"]
    return float(np.clip(command, REFERENCE["min_acceleration_mps2"], REFERENCE["max_acceleration_mps2"]))


def actor_frame(frame):
    snap = frame.observation
    return dict(time=snap.simulation_time, step=snap.active_step, lateral_due=frame.lateral_mask,
                observation_age=snap.observation_age, actor=snap.actor.tolist(), critic=snap.critic.tolist())


def capture_prestate(env, frame, ego_sample):
    conn = env.world.conn
    vehicle = conn.vehicle
    controller = env.controllers[EGO]
    executor = controller.execution
    background = []
    for vehicle_id in sorted(set(vehicle.getIDList()) - {EGO}):
        state = _vehicle(vehicle, vehicle_id)
        state.update(position=vehicle.getPosition(vehicle_id), route=vehicle.getRoute(vehicle_id),
                     vehicle_type=vehicle.getTypeID(vehicle_id), lateral_position=vehicle.getLateralLanePosition(vehicle_id),
                     lateral_speed=vehicle.getLateralSpeed(vehicle_id), speed_mode=vehicle.getSpeedMode(vehicle_id),
                     lane_change_mode=vehicle.getLaneChangeMode(vehicle_id))
        background.append(state)
    delay = env.delay_buffer
    queue = [None if packet is None else (packet[0].tolist(), packet[1]) for packet in delay.queues[EGO]]
    runtime_keys = ("seed", "version", "config_sha256", "route_sha256", "net_sha256", "binary_sha256",
                    "step_s", "speed_mode", "lane_change_mode", "lane_change_request", "observation_version")
    state = dict(decision=actor_frame(frame), ego=ego_sample,
                 ego_route=vehicle.getRoute(EGO), traffic=background,
                 traffic_lights={key: (conn.trafficlight.getProgram(key), conn.trafficlight.getPhase(key),
                                       conn.trafficlight.getNextSwitch(key), conn.trafficlight.getRedYellowGreenState(key))
                                 for key in sorted(conn.trafficlight.getIDList())},
                 runtime={key: env.j2_world.runtime[key] for key in runtime_keys},
                 delay_queue=queue, delay_age=delay.ages[EGO], delay_last=delay.last_observations[EGO].tolist(),
                 delay_rng=delay.rng[EGO].bit_generator.state, delay_seed=delay.seed,
                 action_history=env.action_history.histories[EGO].tolist(),
                 controller=asdict(env.control_state(EGO)),
                 executor=dict(sample=asdict(executor._sample), motion=asdict(executor._motion) if executor._motion else None,
                               events=[event.as_dict() for event in executor.events_since(0)],
                               recovery_steps=executor._recovery_steps, terminal=executor._terminal,
                               stationary_steps=executor._stationary_steps,
                               unknown=executor._unknown, requests=executor._request_count,
                               physical_events=executor._event_count))
    return normalize_ids(state, executor._episode_id)


def eligibility(env, frame, sample, direction, expected):
    ego, control = sample["ego"], sample["control"]
    adjacent = sample["lanes"].get("left" if direction > 0 else "right", {})
    reasons = []
    if not frame.lateral_mask or not ego or not ego["settled"]:
        reasons.append("not_stable_at_lateral_decision")
    if control["physical_phase"] != "idle" or control["request_phase"] not in ("none", "expired"):
        reasons.append("physical_movement_or_live_request_or_unknown")
    if not (adjacent.get("mapping_status") == "mapped" and adjacent.get("legal_lateral_neighbor")):
        reasons.append("unverified_candidate_lane")
    if ego and any(ego.get(key) != value for key, value in expected.items()):
        reasons.append("unexpected_replayed_road_or_lane")
    if env.has_pre_action_missed_exit():
        reasons.append("terminal_before_action")
    return reasons


def watched_sample(env, leader):
    vehicle = env.world.conn.vehicle
    time_loss = vehicle.getTimeLoss(EGO)
    if not isfinite(time_loss) or time_loss < 0:
        time_loss = None
    if not leader or leader not in vehicle.getIDList():
        return dict(time_loss_s=time_loss, original_leader=None)
    return dict(time_loss_s=time_loss, original_leader=_vehicle(vehicle, leader))


def add_station(frames, extras, station, leader):
    for index, row in enumerate(frames):
        ego = row["ego"]
        other = extras.get(index, {}).get("original_leader") or row["vehicles"].get(leader)
        row.update(extras.get(index, {}), route_station_m=station.position(ego),
                   odometer_m=ego["odometer_m"] if ego else None, original_leader=other)
        row["original_leader_front_delta_m"] = None
        row["original_leader_clearance_m"] = None
        if (ego and other and ego["road"] == other["road"] and not ego["road"].startswith(":")
                and leader not in row["teleports"]):
            difference = ego["lane_position_m"] - other["lane_position_m"]
            row["original_leader_front_delta_m"] = difference
            row["original_leader_clearance_m"] = difference - ego["length_m"]


def terminal_outcome(result, frame):
    if not result.done:
        return None
    action_time = frame.observation.simulation_time
    return dict(reason=result.info["terminal_reason"], simulation_time=result.info["simulation_time"],
                action_time=action_time, before_action=not result.advanced,
                effective_time=action_time + DT if result.advanced else action_time)


def event_links(intent, events, requests, maneuvers):
    request = intent["request_id"] if intent else None
    if request is None:
        return dict(request_id=None, event_id=None, maneuver_id=None, observed_events=[])
    own = [row for row in events if any(link["request_id"] == request and link["relation"] == "physical_owner"
                                       for link in row["request_links"])]
    reliable = [row for row in own if row["event_status"] == "completed" and not row["unknown_reason"]]
    associated = reliable[0] if len(own) == len(reliable) == 1 else {}
    candidate = next((row for row in requests if row["request_id"] == request), {})
    return dict(request_id=request, event_id=associated.get("event_id"),
                maneuver_id=associated.get("maneuver_id") or candidate.get("maneuver_id"),
                observed_events=[{key: row.get(key) for key in ("event_id", "event_status", "start_time", "end_time",
                                                               "end_reason", "unknown_reason")} for row in own],
                maneuver_status=next((row["status"] for row in maneuvers
                                      if row["maneuver_id"] == candidate.get("maneuver_id")), None))


def replay_prefix(collector, prefix, *, fingerprint=True, reset=True):
    """Replay raw actions starting at the freshly inserted Ego."""
    env = collector.env
    if reset:
        collector.reset()
    episode = env.controllers[EGO].execution._episode_id
    evidence_hash = sha256() if fingerprint else None
    for action in prefix:
        frame = env.decision_frame()
        result = collector.step(frame, action)
        if evidence_hash is not None:
            evidence = normalize_ids(dict(state=actor_frame(frame), action=result.raw_action.tolist(),
                                          intent=result.info["lateral_control_intent"],
                                          events=result.info["lateral_control_events"],
                                          reward=result.reward, terminal=result.info["terminal_reason"]), episode)
            evidence_hash.update(canonical(evidence))
        if result.done:
            return evidence_hash.hexdigest() if evidence_hash else None, terminal_outcome(result, frame)
    return evidence_hash.hexdigest() if evidence_hash else None, None


def branch_run(case, output, binary, prefix, actor, treatment, checkpoint_environment=None):
    if actor is not None:
        from src.j2_training import policy_action

    output.mkdir()
    driving = DrivingEvaluation(output / "driving")
    if checkpoint_environment is None:
        env = J2LearningEnv(case["config"], binary, output / "sumo", route_sha256=case.get("route_sha256"),
                            driving_evaluation=driving)
    else:
        from src.j2_training import _make_env, _resolve_reward

        args = SimpleNamespace(legal_actions=case.get("legal_actions"), config=case["config"], sumo_binary=binary, output=output,
                               route_sha256=case.get("route_sha256"))
        _resolve_reward(args, checkpoint_environment)
        env = _make_env(args, driving_evaluation=driving)
    collector = J2Collector(env)
    extras, steps = {}, []
    start = perf_counter()
    terminal, intent = None, None
    prestate, split_reasons = None, []
    try:
        prefix_hash, preceding_terminal = replay_prefix(collector, prefix)
        episode = env.controllers[EGO].execution._episode_id
        replay_elapsed = perf_counter() - start
        station = RouteStation(env.lane_network, env.route_lane_plans[EGO])
        if preceding_terminal is None:
            frame = env.decision_frame()
            sample = env._driving_recorder.frames[-1]
            prestate = capture_prestate(env, frame, sample)
            split_reasons = eligibility(env, frame, sample, case["direction"], case.get("expected", {}))
            first_leader = front_leader(sample)
            leader = first_leader["vehicle_id"] if first_leader else None
        else:
            leader = None
            split_reasons = ["prefix_terminated"]
        branch_start = perf_counter()
        verification_elapsed = branch_start - start - replay_elapsed
        if not split_reasons:
            for index in range(round(max(HORIZONS) / DT)):
                frame = env.decision_frame()
                extras[index] = watched_sample(env, leader)
                proposal = (policy_action(actor, frame, "cpu", deterministic=True).tolist() if actor is not None
                            else [reference_acceleration(env), None])
                lateral = 5. * treatment if index == 0 else 0.
                result = collector.step(frame, (proposal[0], lateral))
                step_intent = result.info["lateral_control_intent"]
                if index == 0:
                    intent = step_intent
                elif step_intent and (step_intent["request_id"] is not None or step_intent["actor_direction"] != 0):
                    raise RuntimeError("Unexpected lateral action after the intervention")
                steps.append(dict(**actor_frame(frame), proposal=proposal, action=result.raw_action.tolist(),
                                  intent=step_intent, advanced=result.advanced, reward=result.reward,
                                  reward_components=result.info["reward_components"]))
                terminal = terminal_outcome(result, frame)
                if terminal:
                    break
            if terminal is None:
                extras[len(steps)] = watched_sample(env, leader)
        branch_elapsed = perf_counter() - branch_start
    finally:
        close_start = perf_counter()
        env.close()
        close_elapsed = perf_counter() - close_start

    archive = next((output / "driving").glob("episode-*"))
    trace = read_jsonl(archive / "trajectory.jsonl.gz")[len(prefix):] if prestate is not None else []
    advanced = sum(step["advanced"] for step in steps)
    if trace and (len(trace) != advanced + 1 or any(
        abs(row["time"] - trace[0]["time"] - index * DT) > 1e-6 for index, row in enumerate(trace)
    )):
        raise RuntimeError("Recorder frames are inconsistent with the executed Ego intervals")
    add_station(trace, extras, station, leader)
    if treatment == 0 and intent and intent["request_id"] is not None:
        raise RuntimeError("KEEP unexpectedly submitted a request")
    links = event_links(intent, read_jsonl(archive / "events.jsonl.gz"), read_jsonl(archive / "requests.jsonl.gz"),
                        read_jsonl(archive / "maneuvers.jsonl.gz"))
    if prestate is not None:
        write_json(output / "prestate.json", prestate)
    with gzip.open(output / "branch.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(dict(trace=trace, decisions=steps), stream, allow_nan=False, separators=(",", ":"))
    branch = dict(trace=trace, steps=steps, advanced=advanced, terminal=terminal,
                  preceding_terminal=preceding_terminal, intent=intent, **links)
    state_hashes = {part: digest(value) for part, value in prestate.items()} if prestate else {}
    evidence = dict(prestate_hash=digest(prestate) if prestate else None, prestate_section_hashes=state_hashes,
                    prefix_replay_hash=prefix_hash, split_reasons=split_reasons,
                    branch_hash=digest(normalize_ids(branch, episode)), traffic_seed=env.j2_world.seed,
                    replay_seconds=replay_elapsed, verification_seconds=verification_elapsed,
                    intervention_seconds=branch_elapsed, close_seconds=close_elapsed,
                    driving_archive=str(archive), output_bytes=sum(path.stat().st_size for path in output.rglob("*")
                                                                  if path.is_file()))
    write_json(output / "manifest.json", evidence)
    return branch, evidence


def comparison_series(lc, keep):
    """Expose the pointwise replay evidence, including each branch's longer tail."""
    total = max(len(lc["trace"]), len(keep["trace"]))
    cumulative = {"lc": 0., "keep": 0.}
    result = []
    for index in range(total):
        row = dict(elapsed_s=index * DT)
        for name, branch in (("lc", lc), ("keep", keep)):
            trace = branch["trace"]
            frame = trace[index] if index < len(trace) else None
            if frame is None:
                row[name] = None
                continue
            if index:
                cumulative[name] += DT * trace[index - 1]["ego"]["speed_mps"]
            ego = frame["ego"]
            row[name] = dict(speed_mps=ego["speed_mps"] if ego else None, distance_m=cumulative[name],
                             route_station_m=frame["route_station_m"],
                             route_progress_m=delta(trace, "route_station_m", index),
                             original_leader_clearance_m=frame["original_leader_clearance_m"],
                             lateral_speed_mps=ego["lateral_speed_mps"] if ego else None,
                             lane=ego["lane"] if ego else None)
        a, b = row["lc"], row["keep"]
        row["common_gain_m"] = a["distance_m"] - b["distance_m"] if a and b else None
        row["route_progress_gain_m"] = (a["route_progress_m"] - b["route_progress_m"]
                                        if a and b and a["route_progress_m"] is not None
                                        and b["route_progress_m"] is not None else None)
        result.append(row)
    return result


def run_pair(case, root, binary):
    import torch

    torch.set_num_threads(1)
    pair_id = case["pair_id"]
    if (not pair_id or Path(pair_id).name != pair_id or pair_id in (".", "..")
            or type(case["decision_step"]) is not int or case["decision_step"] < 0
            or type(case["direction"]) is not int or abs(case["direction"]) != 1):
        raise ValueError(f"Invalid counterfactual case: {case}")
    prefix = read_prefix(Path(case["prefix"]), case["decision_step"])
    checkpoint_environment = None
    if case.get("checkpoint"):
        from src.j2_checkpoint import read_checkpoint
        from src.j2_training import _policy_from_checkpoint

        checkpoint = Path(case["checkpoint"])
        state = read_checkpoint(checkpoint)
        actor, _ = _policy_from_checkpoint(state, "cpu", case.get("variant"))
        policy = dict(name=f"deterministic_actor_{actor.variant}", checkpoint=str(checkpoint),
                      checkpoint_sha256=file_sha256(checkpoint), variant=actor.variant)
        if case.get("checkpoint_environment") or state.get("action_semantics", {}).get("lateral_mapping"):
            checkpoint_environment = {key: state[key] for key in ("reward_version", "reward_parameters", "action_version") if key in state}
            policy["checkpoint_environment"] = checkpoint_environment
    else:
        if case.get("checkpoint_environment"):
            raise ValueError("Counterfactual checkpoint environment requires a checkpoint")
        actor, policy = None, REFERENCE
    out = root / pair_id
    out.mkdir()
    print(f"started {pair_id} | {case['decision_step']} | {policy['name']}", flush=True)
    lc, lc_evidence = branch_run(case, out / "lc", binary, prefix, actor, case["direction"], checkpoint_environment)
    keep, keep_evidence = branch_run(case, out / "keep", binary, prefix, actor, 0, checkpoint_environment)
    hashes = "prestate_hash", "prefix_replay_hash"
    prestate_match = (lc_evidence["prestate_hash"] is not None
                      and all(lc_evidence[key] == keep_evidence[key] for key in hashes))
    mismatch = sorted(key for key in lc_evidence["prestate_section_hashes"].keys()
                      | keep_evidence["prestate_section_hashes"].keys()
                      if lc_evidence["prestate_section_hashes"].get(key)
                      != keep_evidence["prestate_section_hashes"].get(key))
    repeats = {}
    if case.get("repeat"):
        for name, treatment, evidence in (("lc", case["direction"], lc_evidence), ("keep", 0, keep_evidence)):
            _, duplicate = branch_run(case, out / f"{name}-repeat", binary, prefix, actor, treatment,
                                      checkpoint_environment)
            repeats[name] = dict(match=all(evidence[key] == duplicate[key] for key in (*hashes, "branch_hash")),
                                 evidence=duplicate)
    eligible = not lc_evidence["split_reasons"] and not keep_evidence["split_reasons"]
    treatment_match = bool(lc["steps"] and keep["steps"] and lc["intent"] and keep["intent"]
                           and lc["steps"][0]["proposal"] == keep["steps"][0]["proposal"]
                           and lc["steps"][0]["action"][0] == keep["steps"][0]["action"][0]
                           and lc["intent"]["actor_direction"] == case["direction"]
                           and keep["intent"]["actor_direction"] == 0)
    valid = prestate_match and eligible and treatment_match and all(row["match"] for row in repeats.values())
    decision_time = lc["trace"][0]["time"] if lc["trace"] else None
    if eligible:
        ego = lc["trace"][0]["ego"]
        roles = dict(source=dict(road=ego["road"], lane=ego["lane"]),
                     target=dict(road=ego["road"], lane=ego["lane"] + case["direction"]))
        windows = [compare_window(lc, keep, horizon, DT, roles, valid) for horizon in HORIZONS]
    else:
        windows = [dict(horizon=horizon, evaluation_valid=False, invalid_reason="ineligible_prestate",
                        counterfactual_gain=None, lc_distance=None, keep_distance=None,
                        mean_speed_gain=None, route_progress_gain=None, common_time_s=0., common_gain_m=None)
                   for horizon in HORIZONS]
    for window in windows:
        if not window["evaluation_valid"] and eligible and not valid:
            window["invalid_reason"] = ("prestate_or_prefix_mismatch" if not prestate_match else
                                        "intervention_mismatch" if not treatment_match else "repeat_mismatch")
    with gzip.open(out / "series.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(comparison_series(lc, keep) if valid else [], stream, allow_nan=False)
    def outcome(branch):
        return {key: branch.get(key) for key in ("terminal", "preceding_terminal", "intent", "advanced",
                                                  "request_id", "event_id", "maneuver_id", "observed_events",
                                                  "maneuver_status")}
    result = dict(schema="j2_counterfactual_v1", pair_id=pair_id, case=case,
                  traffic_seed=lc_evidence["traffic_seed"], decision_time=decision_time,
                  decision_step=case["decision_step"], candidate_direction=case["direction"],
                  longitudinal_policy=policy, prefix_hash=lc_evidence["prefix_replay_hash"],
                  input_prefix_sha256=file_sha256(Path(case["prefix"])),
                  prestate_match=prestate_match, differing_sections=mismatch, eligible=eligible,
                  treatment_match=treatment_match, repeats=repeats, lc_evidence=lc_evidence, keep_evidence=keep_evidence,
                  lc_outcome=outcome(lc), keep_outcome=outcome(keep), windows=windows)
    write_json(out / "pair.json", result)
    print(f"finished {pair_id} | valid windows {sum(row['evaluation_valid'] for row in windows)}/5", flush=True)
    return result


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path, help="JSON array of case specifications")
    parser.add_argument("--sumo-binary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel independent cases")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    if not cases or len({case["pair_id"] for case in cases}) != len(cases) or args.jobs < 1:
        parser.error("Provide distinct case IDs and at least one case and worker")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if args.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(run_pair, case, args.output, args.sumo_binary) for case in cases]
            for future in futures:
                future.result()
    else:
        for case in cases:
            run_pair(case, args.output, args.sumo_binary)
    write_json(args.output / "manifest.json", dict(case_file_sha256=file_sha256(args.cases),
                                                  pairs=[case["pair_id"] for case in cases]))


if __name__ == "__main__":
    main()
