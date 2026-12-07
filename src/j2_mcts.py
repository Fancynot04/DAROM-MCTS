"""Pure UCT for J2 with isolated native SUMO branches."""

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
import gzip
import json
from math import ceil, log, sqrt
from pathlib import Path
from random import Random
import re
from statistics import mean, median
import subprocess
import sys
from time import perf_counter
import traceback
from xml.etree import ElementTree as ET

from src.j2_mcts_fork import ForkDeadline, ForkRollouts, bootstrap_affinity, restore_affinity

_import_affinity = bootstrap_affinity() if __name__ == "__main__" else None

from traci.exceptions import FatalTraCIError, TraCIException

from src.envs.control import LANE_CHANGE_EDGES
from src.envs.j2_driving_evaluation import DrivingEvaluation
from src.envs.j2_driving_samples import EGO, _vehicle, sample
from src.envs.j2_learning import J2Collector
from src.envs.lane_change_gate import LaneChangeGate
from src.experiment_tracking import sha256
from src.j2_counterfactual import (
    DT, REFERENCE, capture_prestate, digest, normalize_ids, reference_acceleration, replay_prefix, terminal_outcome,
    write_json,
)
from src.j2_counterfactual_metrics import RouteStation
from src.j2_driving_behavior import topology_transitions
from src.j2_implicit_reward import J2ImplicitRewardEnv
from src.j2_mcts_safety import BackupConfig, BackupTrace, FEASIBLE, INFEASIBLE, INSUFFICIENT

if _import_affinity is not None:
    restore_affinity(_import_affinity)

CONDITION = "无观测延迟、同 SUMO 模型推演的理想化规划基线"
MACRO_STEPS = 5
ACCELS = (-4., -2., 0., 1., 2.)
LATERALS = (0., -5., 5.)
ACTION_ORDER = tuple((a, lateral) for a in ACCELS for lateral in LATERALS)
FALLBACK = (-4., 0.)
EXTENDED_ACTION_ORDER = tuple((-5., lateral) for lateral in LATERALS) + ACTION_ORDER
HARD_FIRST = frozenset(("Collision", "Emergency Braking", "Missed Exit"))
TERMINAL_FAILURES = (*sorted(HARD_FIRST), "Stalled", "Timeout")
DEV_SEEDS = (44001, 44003, 44004, 44005, 44006, 44101, 44102, 44103, 44104, 44105)
FORMAL_SEEDS = tuple(range(22001, 22051))
PROFILE_ROOTS = ("following", "moving", "exit")
SEARCH_TIMES = ("startup", "reload", "replay", "rollout", "tree", "validation")
SEARCH_COUNTS = ("startup_calls", "reload_calls", "replay_calls", "replay_steps",
                 "future_calls", "predicted_steps")
ROLLOUT_GATE = LaneChangeGate()
TTC_EXPOSURE_THRESHOLD_S = 1.5
TTC_EXPOSURE_WEIGHT = .04


@dataclass(frozen=True)
class SearchConfig:
    iterations: int = 30
    horizon_macros: int = 12
    exploration: float = sqrt(2)
    reference_speed_mps: float = 27.
    prepare_distance_m: float = 480.
    gap_lookahead_m: float = 100.
    clearance_base_m: float = 4.
    clearance_headway_s: float = 1.4
    route_seconds_per_lane: float = 6.
    gap_penalty_scale: float = 1.
    max_cost_s: float = 250.
    arrival_return: float = 1.
    arrival_time_weight: float = .25
    horizon_return: float = .5
    failure_return: float = -1.
    rollout: str = "random"
    ttc_exposure: bool = False
    root_selection: str = "visits"
    backup: BackupConfig | None = None
    extended_braking: bool = False

    def __post_init__(self):
        if self.rollout not in ("random", "following"):
            raise ValueError("Unknown rollout policy")
        if self.root_selection not in ("visits", "q"):
            raise ValueError("Unknown root selection policy")
        if self.extended_braking and self.backup is None:
            raise ValueError("Expanded braking requires a backup safety check")

    @property
    def action_order(self):
        return EXTENDED_ACTION_ORDER if self.extended_braking else ACTION_ORDER

    @classmethod
    def driving_variant(cls, variant):
        if variant not in ("v2", "v3-a", "v3-b", "v3-c"):
            raise ValueError("Unknown driving variant")
        return cls(iterations=20, rollout="following", root_selection="q" if variant == "v3-a" else "visits",
                   backup=BackupConfig() if variant in ("v3-b", "v3-c") else None,
                   extended_braking=variant == "v3-c")

    def score(self, elapsed, reason, remaining=0., lanes=0, split=0., gap_ratio=1.):
        if reason in TERMINAL_FAILURES:
            return self.failure_return, {"elapsed_s": elapsed, "terminal": reason}
        if reason == "Arrived":
            value = self.arrival_return - self.arrival_time_weight * min(elapsed / self.max_cost_s, 1.)
            return value, {"elapsed_s": elapsed, "terminal": reason}
        if reason is not None:
            raise ValueError(f"Unknown planning outcome: {reason}")
        urgency = 1. - min(max(split / self.prepare_distance_m, 0.), 1.)
        preparing = self.route_seconds_per_lane * lanes * urgency * (
            1. + self.gap_penalty_scale * (1. - gap_ratio)
        )
        cost = elapsed + remaining / self.reference_speed_mps + preparing
        return self.horizon_return - min(max(cost / self.max_cost_s, 0.), 1.), dict(
            elapsed_s=elapsed, remaining_m=remaining, remaining_time_s=remaining / self.reference_speed_mps,
            needed_lane_changes=lanes, distance_to_split_m=split, gap_ratio=gap_ratio,
            urgency=urgency, preparing_s=preparing, cost_s=cost,
        )

    def manifest(self):
        rollout_parameters = None if self.rollout == "random" else dict(
            longitudinal=REFERENCE, gap_gate=asdict(ROLLOUT_GATE), prepare_distance_m=self.prepare_distance_m)
        safety_parameters = (dict(threshold_s=TTC_EXPOSURE_THRESHOLD_S, scale_s=1., max_penalty=TTC_EXPOSURE_WEIGHT)
                             if self.ttc_exposure else None)
        return {**asdict(self), "rollout_parameters": rollout_parameters, "safety_parameters": safety_parameters,
                "formula": {
            "clearance_m": "clearance_base_m + clearance_headway_s * current_speed_mps",
            "gap_ratio": "clip(min_adjacent_bumper_gap_m / clearance_m, 0, 1); 1 for no relevant neighbor",
            "urgency": "1 - clip(distance_to_E77_end_m / prepare_distance_m, 0, 1)",
            "preparing_s": "route_seconds_per_lane * required_lane_changes * urgency * (1 + gap_penalty_scale * (1 - gap_ratio))",
            "cost_s": "elapsed_s + remaining_distance_to_D3_destination_m/reference_speed_mps + preparing_s",
            "cutoff": "horizon_return - clip(cost_s/max_cost_s, 0, 1)",
            "arrived": "arrival_return - arrival_time_weight * clip(elapsed_s/max_cost_s, 0, 1)",
            "failure": "failure_return",
            "uct": "mean_return + exploration * sqrt(log(parent_visits)/child_visits)",
        }}


def supports_fork(settings, *, development=False):
    baseline = SearchConfig.driving_variant("v3-b")
    return (settings == replace(baseline, iterations=settings.iterations)
            and (settings.iterations == baseline.iterations or development and settings.iterations > 0))


@dataclass
class Node:
    visits: int = 0
    total_value: float = 0.
    children: dict = field(default_factory=dict)
    outcomes: Counter = field(default_factory=Counter)
    first_macro_failures: Counter = field(default_factory=Counter)
    later_failures: Counter = field(default_factory=Counter)
    first_failure: dict | None = None
    last_breakdown: dict | None = None

    @property
    def mean(self):
        return self.total_value / self.visits if self.visits else None

    def update(self, value, outcome):
        self.visits += 1
        self.total_value += value
        self.outcomes[outcome] += 1


def legal_actions(env, action_order=ACTION_ORDER):
    ctl = env.control_state(EGO)
    position = env._route_lane_position(EGO)
    directions = {0.}
    if (ctl.lateral_decision_due and ctl.road in LANE_CHANGE_EDGES and position
            and (ctl.physical_phase != "unknown" or ctl.recovery_ready)):
        neighbors = env.route_lane_plans[EGO].lateral_neighbors.get(position, ())
        index, lane = position
        for raw, shift in ((-5., -1), (5., 1)):
            target = lane + shift
            if (index, target) not in neighbors:
                continue
            if ctl.recovery_ready:
                speed = env.world.conn.vehicle.getSpeed(EGO)
                if env.controllers[EGO].check_lateral_recovery(shift, target, speed)["blocked_by"]:
                    continue
            directions.add(raw)
    return tuple(action for action in action_order if action[1] in directions)


@dataclass
class FrontTtc:
    measured_steps: int = 0
    below_threshold_steps: int = 0
    minimum_s: float | None = None
    exposure_s: float = 0.

    def observe(self, ttc):
        if ttc is None:
            return
        self.measured_steps += 1
        self.minimum_s = ttc if self.minimum_s is None else min(self.minimum_s, ttc)
        if ttc < TTC_EXPOSURE_THRESHOLD_S:
            self.below_threshold_steps += 1
            self.exposure_s += DT * (1. - ttc / TTC_EXPOSURE_THRESHOLD_S)

    def adjust(self, value, outcome):
        if outcome in TERMINAL_FAILURES:
            return value
        return value - TTC_EXPOSURE_WEIGHT * min(1., self.exposure_s)


def advance_macro(collector, action, *, history=None, write_step=None, timing=None, safety=None, observe_step=None, live_reward=None):
    """Execute the same five microsteps in the search and in the driving process."""
    env = collector.env
    executed = 0
    terminal = None
    if not env.control_state(EGO).lateral_decision_due:
        raise RuntimeError("A macro action must begin on a J2 lateral decision frame")
    for index in range(MACRO_STEPS):
        started = perf_counter() if timing is not None else None
        frame = env.decision_frame()
        raw = (action[0], action[1] if index == 0 else 0.)
        route_node = env._route_lane_position(EGO) if write_step else None
        result = collector.step(frame, raw)
        terminal = terminal_outcome(result, frame)
        if live_reward is not None:
            live_reward.observe(result, DT)
        if result.advanced:
            executed += 1
            if history is not None:
                history.append(raw)
            if safety is not None:
                safety.observe(result.info["implicit_reward_state"]["front"]["ttc_s"])
            if observe_step is not None:
                observe_step(env, terminal)
        if timing is not None:
            timing["execution_seconds"] += perf_counter() - started
        if write_step is not None:
            started = perf_counter()
            info = result.info
            conn = env.world.conn
            after = sample(env, collisions=conn.simulation.getCollidingVehiclesIDList(),
                           arrivals=conn.simulation.getArrivedIDList(),
                           emergency_stops=conn.simulation.getEmergencyStoppingVehiclesIDList())
            miss_basis = None
            if terminal and terminal["reason"] == "Missed Exit":
                plan = env.route_lane_plans[EGO]
                node = env.route_lane_positions[EGO] if result.advanced else route_node
                miss_basis = ("route_or_lane_unreachable" if node not in plan.signed_changes else
                              "approaching_nonconnecting_lane")
            write_step(dict(step=frame.observation.active_step, time_s=frame.observation.simulation_time,
                            requested=raw, advanced=result.advanced, control=info["control_trace"],
                            speed_before_mps=float(frame.observation.critic[2]),
                            intent=info["lateral_control_intent"], events=info["lateral_control_events"],
                            route_node_before=route_node, trajectory=after,
                            termination=terminal, missed_exit_basis=miss_basis))
            if timing is not None:
                timing["step_log_seconds"] += perf_counter() - started
        if terminal is not None:
            break
    return executed, terminal


class RouteCost:
    def __init__(self, env):
        plan = env.route_lane_plans[EGO]
        goal = env.route_goals[EGO]
        self.station = RouteStation(env.lane_network, plan)
        finish = len(plan.route) - 1
        split = finish - 1
        goal_offset, _ = self.station.lanes[finish, f"{goal.edge}_0"]
        start, length = self.station.lanes[split, f"{plan.route[split]}_0"]
        self.goal = goal_offset + goal.position
        self.split = start + length

    def evaluate(self, env, elapsed, terminal, config):
        if terminal:
            return config.score(elapsed, terminal["reason"])
        conn = env.world.conn
        vehicle = conn.vehicle
        ego = _vehicle(vehicle, EGO)
        station = self.station.position(ego)
        if station is None:
            raise RuntimeError(f"No common route station for {ego['lane_id']}")
        node = env._route_lane_position(EGO)
        signed = env.route_lane_plans[EGO].signed_changes.get(node)
        if signed is None:
            raise RuntimeError(f"Unreachable lane without task termination: {node}")
        gap_ratio = 1.
        if signed and ego["road"] in LANE_CHANGE_EDGES:
            side = "Left" if signed > 0 else "Right"
            desired = config.clearance_base_m + config.clearance_headway_s * ego["speed_mps"]
            gaps = []
            for role in ("Leaders", "Followers"):
                for other, gap in getattr(vehicle, f"get{side}{role}")(EGO):
                    if other and gap <= config.gap_lookahead_m:
                        gaps.append(gap + vehicle.getMinGap(EGO if role == "Leaders" else other))
            if gaps:
                gap_ratio = min(max(min(gaps) / desired, 0.), 1.)
        return config.score(elapsed, None, max(0., self.goal - station), abs(signed),
                            max(0., self.split - station), gap_ratio)


def following_rollout_action(env, legal, route, config):
    """Follow the current lane unless a safe step is needed to prepare for the exit."""
    reference = reference_acceleration(env)
    acceleration = min(ACCELS, key=lambda candidate: abs(candidate - reference))
    state = env.control_state(EGO)
    if (not any(action[1] for action in legal) or
            (not state.recovery_ready
             and (state.physical_phase != "idle" or state.request_phase not in ("none", "expired")))):
        return acceleration, 0.

    position = env._route_lane_position(EGO)
    signed = env.route_lane_plans[EGO].signed_changes.get(position, 0)
    if not signed:
        return acceleration, 0.
    direction = 1 if signed > 0 else -1
    action = acceleration, 5. * direction
    if action not in legal:
        return acceleration, 0.

    vehicle = env.world.conn.vehicle
    ego = _vehicle(vehicle, EGO)
    station = route.station.position(ego)
    if station is None or route.split - station > config.prepare_distance_m:
        return acceleration, 0.
    target = position[1] + direction
    if not state.recovery_ready and ROLLOUT_GATE.check(vehicle, EGO, direction, ego["speed_mps"], target)["blocked_by"]:
        return acceleration, 0.
    return action


def select_action(node, legal, config):
    unvisited = [action for action in legal if action not in node.children]
    if unvisited:
        return unvisited[0], True
    def ucb(action):
        child = node.children[action]
        return child.mean + config.exploration * sqrt(log(node.visits) / child.visits)
    return max(legal, key=ucb), False


def ranked_root(root, selection="visits", action_order=ACTION_ORDER):
    def rank(action):
        child = root.children[action]
        statistics = (child.mean, child.visits) if selection == "q" else (child.visits, child.mean)
        return (*statistics, -action_order.index(action))

    eligible = [action for action, child in root.children.items()
                if child.visits and not HARD_FIRST.intersection(child.first_macro_failures)]
    return sorted(eligible, key=rank, reverse=True)


def select_root(root, selection="visits", action_order=ACTION_ORDER):
    ranked = ranked_root(root, selection, action_order)
    if ranked:
        return ranked[0], None
    return FALLBACK, "all_visited_rejected" if root.children else "budget_no_visited_action"


def root_state(env):
    state = capture_prestate(env, env.decision_frame(), sample(env))
    conn = env.world.conn
    detector = env.stall_detectors[EGO]
    state["stall_window"] = dict(clear=list(detector.clear_progress), pending=detector.pending_progress,
                                 previous=detector.previous_raw, block_started=detector.block_started,
                                 first_clear=detector.first_clear_time, block_cleared=detector.block_cleared_window,
                                 trigger=detector.trigger_time, block_reason=detector.block_reason)
    vehicle = conn.vehicle
    state["active_modes"] = (vehicle.getSpeedMode(EGO), vehicle.getLaneChangeMode(EGO), vehicle.getMaxSpeedLat(EGO))
    return digest(state)


def summary_rows(root, legal):
    rows = []
    for action in legal:
        child = root.children.get(action, Node())
        rows.append(dict(action=action, visits=child.visits, total_value=child.total_value,
                         q=child.mean, outcomes=dict(child.outcomes),
                         rejected=bool(HARD_FIRST.intersection(child.first_macro_failures)),
                         first_macro_failures=dict(child.first_macro_failures), first_failure=child.first_failure,
                         later_failures=dict(child.later_failures),
                         score_example=child.last_breakdown))
    return rows


def restore_root(worker, live, history, expected, times, counts):
    """Reset and replay the complete prefix without sharing the driving connection."""
    worker = J2Collector(worker.env)
    env = worker.env
    world = env.j2_world
    reset_kind = "reload" if world.reload_on_reset and world.conn is not None else "startup"
    counts[f"{reset_kind}_calls"] += 1
    start = perf_counter()
    try:
        worker.reset()
    finally:
        times[reset_kind] += perf_counter() - start
    start = perf_counter()
    counts["replay_calls"] += 1
    try:
        _, preceding = replay_prefix(worker, history, fingerprint=False, reset=False)
    finally:
        times["replay"] += perf_counter() - start
        counts["replay_steps"] += env.active_steps[EGO]
    start = perf_counter()
    if preceding or (live is not None and env.world.conn is live.world.conn) or root_state(env) != expected:
        raise RuntimeError("Independent replay did not restore the real decision state")
    times["validation"] += perf_counter() - start
    return worker


def probe_backup(worker, first, backup, config, deadline):
    trace = BackupTrace(worker.env, config, DT)
    steps, terminal = advance_macro(worker, first, observe_step=trace.observe)

    def result(status, reason, margins=None):
        return trace.evidence(status, reason, first_steps=steps, backup_action=backup,
                              terminal=terminal, margins=margins)

    if terminal and terminal["reason"] in HARD_FIRST:
        return result(INFEASIBLE, "first_macro_" + terminal["reason"])
    if terminal and terminal["reason"] == "Arrived" and not trace.path_issue:
        return result(FEASIBLE, "arrived_in_first_macro")
    margins = {}
    reason = "backup_horizon"
    trace.braking = True
    for _ in range(config.max_macros):
        if terminal or (deadline is not None and perf_counter() >= deadline):
            break
        _, terminal = advance_macro(worker, backup, observe_step=trace.observe)
        if terminal:
            if terminal["reason"] == "Arrived" and not trace.path_issue:
                return result(FEASIBLE, "arrived_under_backup")
            break
        if trace.path_issue:
            reason = trace.path_issue
            margins = {}
            continue
        margins, issue = trace.reserve(worker.env)
        if not issue:
            return result(FEASIBLE, "verified_residual_stopping_margin", margins)
        reason = issue
    if terminal:
        reason = "backup_" + terminal["reason"] if terminal["reason"] != "Arrived" else trace.path_issue
    elif deadline is not None and perf_counter() >= deadline:
        reason = "computation_limit"
    return result(INSUFFICIENT, reason, margins)


def safety_root(root, legal, config, probe, *, audit=False, deadline=None, candidates=None, reopening=None):
    ranked = ranked_root(root, config.root_selection, config.action_order)
    ranked.extend(action for action in legal if action not in root.children)
    if candidates is not None:
        ranked = [action for action in ranked if action in candidates]
    records = {action: [] for action in legal}
    rejected = {action: child.first_failure for action, child in root.children.items()
                if HARD_FIRST.intersection(child.first_macro_failures)}
    brakes = (FALLBACK, (-5., 0.)) if config.extended_braking else (FALLBACK,)
    priority = ranked[:config.backup.priority_probes]
    # Try the ranking first. Reserve probes for immediate brake/keep and, in C,
    # also allow a stronger backup when the original one fails.
    trials = [(action, FALLBACK) for action in (*priority, *brakes)]
    if config.extended_braking:
        trials.extend((action, brakes[-1]) for action in (*brakes, *priority))
    trials.extend((action, FALLBACK) for action in ranked)
    calls = 0

    def try_trials(options, budget):
        nonlocal calls
        limit = calls + budget
        for action, backup in dict.fromkeys(options):
            if calls >= limit or (deadline is not None and perf_counter() >= deadline):
                break
            if action not in records or action in rejected:
                continue
            evidence = probe(action, backup)
            records[action].append(evidence)
            calls += 1
            if evidence["status"] == FEASIBLE:
                return action
            if evidence["status"] == INFEASIBLE:
                rejected[action] = evidence["terminal"]
        return None

    selected = try_trials(trials, config.backup.max_probes)
    if selected is None and candidates is not None and (deadline is None or perf_counter() < deadline):
        # Use the same check and original action order for excluded actions.
        # Keep first-pass evidence for the original risk-minimization fallback.
        reopening.extend(action for action in legal if action not in candidates)
        selected = try_trials(((action, FALLBACK) for action in reopening), len(reopening))

    if selected is None:
        def risk(item):
            action, evidence = item
            terminal = evidence["terminal"]
            ttc, gap = evidence["min_observed_ttc_s"], evidence["min_observed_gap_m"]
            return (evidence["first_steps"] + evidence["backup_steps"], terminal is None,
                    ttc if ttc is not None else float("inf"), gap if gap is not None else float("inf"),
                    action[1] == 0., -config.action_order.index(action))

        compared = [(action, path) for action, paths in records.items() if action not in rejected for path in paths]
        if compared:
            selected = max(compared, key=risk)[0]
        else:
            # If every first action already fails, delay the recorded failure as far as possible.
            selected = max(rejected, key=lambda action: (rejected[action]["reason"] != "Collision",
                                                        rejected[action]["effective_time"], action == brakes[-1]),
                           default=brakes[-1])
        fallback = "risk_minimization"
    else:
        fallback = "verified_backup" if selected in brakes and selected not in priority else None

    if audit:
        for action in ranked:
            if action in rejected or (deadline is not None and perf_counter() >= deadline):
                continue
            for backup in brakes:
                if deadline is not None and perf_counter() >= deadline:
                    break
                if any(path["status"] == FEASIBLE or path["backup_action"] == backup for path in records[action]):
                    continue
                evidence = probe(action, backup)
                records[action].append(evidence)
                if evidence["status"] == INFEASIBLE:
                    rejected[action] = evidence["terminal"]
                    break

    rows = {}
    for action, paths in records.items():
        status = (INFEASIBLE if action in rejected else
                  FEASIBLE if any(path["status"] == FEASIBLE for path in paths) else INSUFFICIENT)
        rows[action] = dict(status=status, first_macro_failure=rejected.get(action), probes=paths,
                            reason=("first_macro_failure" if status == INFEASIBLE else
                                    "simulated_backup" if status == FEASIBLE else
                                    "no_witness" if paths else "probe_budget_or_rank"))
    return selected, fallback, rows, calls


def simulate_iteration(worker, root, root_legal, config, rng, times, counts, partition_root, *, root_override=None):
    """Follow one UCT path and evaluate its suffix before the parent backs it up."""
    env = worker.env
    start = perf_counter()
    evaluator = RouteCost(env)
    times["validation"] += perf_counter() - start
    node = root
    tree_actions = []
    terminal = None
    first_terminal = None
    all_steps = 0
    safety = FrontTtc()
    counts["future_calls"] += 1
    for depth in range(config.horizon_macros):
        advance_started = perf_counter()
        if depth == 0 and (partition_root is not None or root_override is not None):
            legal = root_override if root_override is not None else root_legal
        else:
            legal = legal_actions(env, config.action_order)
        times["rollout"] += perf_counter() - advance_started
        start = perf_counter()
        action, expanded = select_action(node, legal, config)
        child = node.children.get(action, Node()) if expanded else node.children[action]
        tree_actions.append(action)
        times["tree"] += perf_counter() - start
        start = perf_counter()
        steps, terminal = advance_macro(worker, action, safety=safety)
        if depth == 0:
            first_terminal = terminal
        all_steps += steps
        counts["predicted_steps"] += steps
        times["rollout"] += perf_counter() - start
        node = child
        if terminal or expanded:
            break
    tree_steps = all_steps
    rollout_macros = 0
    start = perf_counter()
    for _ in range(len(tree_actions), config.horizon_macros):
        if terminal:
            break
        legal = legal_actions(env, config.action_order)
        action = (rng.choice(legal) if config.rollout == "random"
                  else following_rollout_action(env, legal, evaluator, config))
        steps, terminal = advance_macro(worker, action, safety=safety)
        all_steps += steps
        counts["predicted_steps"] += steps
        rollout_macros += 1
    value, breakdown = evaluator.evaluate(env, all_steps * DT, terminal, config)
    outcome = terminal["reason"] if terminal else "Horizon"
    if config.ttc_exposure:
        adjusted = safety.adjust(value, outcome)
        breakdown = dict(**breakdown, unpenalized_value=value, ttc_penalty=value-adjusted)
        value = adjusted
    times["rollout"] += perf_counter() - start
    sample = dict(root_action=tree_actions[0], tree_actions=tree_actions, tree_depth=len(tree_actions),
                  tree_steps=tree_steps, rollout_macros=rollout_macros, rollout_steps=all_steps - tree_steps,
                  random_macros=rollout_macros if config.rollout == "random" else 0,
                  random_steps=all_steps - tree_steps if config.rollout == "random" else 0,
                  predicted_steps=all_steps, outcome=outcome, value=value,
                  first_macro_terminal=first_terminal, terminal=terminal, front_ttc=asdict(safety))
    return sample, breakdown


def search(live, worker, history, config, rng, *, deadline=None, partition_root=None, audit_safety=False, fork=None,
           root_override=None, collect=False, development=False):
    """A new tree per real decision. Only the caller applies the selected action."""
    started = perf_counter()
    if fork is not None and (fork.live.env is not live or worker is not None or partition_root is not None
                             or not supports_fork(config, development=development)):
        raise ValueError("Fork search requires the live collector and frozen serial V3-B settings")
    root = Node()
    if partition_root is None:
        root_legal = legal_actions(live, config.action_order)
        preterminal = live.has_pre_action_missed_exit()
        expected = None if preterminal else root_state(live)
        if live.active_steps[EGO] != len(history):
            raise RuntimeError("The real action history is incomplete")
    else:
        root_legal, expected = partition_root
        preterminal = False
        if (live is not None or not root_legal or not expected or config.backup is not None
                or config.root_selection != "visits"):
            raise ValueError("A worker partition must receive the live fingerprint and its assigned actions")
    if root_override is not None and (partition_root is not None or not root_override
                                      or len(set(root_override)) != len(root_override)
                                      or not set(root_override) <= set(root_legal)
                                      or config.backup is None or audit_safety):
        raise ValueError("Root guidance requires legal actions and serial V3-B safety")
    times = Counter()
    counts = Counter()
    samples = []
    expired = False
    error = None
    times["validation"] = perf_counter() - started

    iteration_options = {} if root_override is None else {"root_override": root_override}

    def fork_iteration(collector):
        child_times, child_counts = Counter(), Counter()
        sample, breakdown = simulate_iteration(collector, root, root_legal, config, rng, child_times, child_counts, None,
                                                **iteration_options)
        return sample, breakdown, child_times, child_counts

    try:
        for _ in range(0 if preterminal else config.iterations):
            if deadline is not None and perf_counter() >= deadline:
                expired = True
                break
            if fork is None:
                worker = restore_root(worker, live, history, expected, times, counts)
                sample, breakdown = simulate_iteration(worker, root, root_legal, config, rng, times, counts, partition_root,
                                                        **iteration_options)
            else:
                sample, breakdown, child_times, child_counts = fork.run(fork_iteration, deadline)
                times.update(child_times)
                counts.update(child_counts)
            start = perf_counter()
            tree_actions = sample["tree_actions"]
            counts["depth"] = max(counts["depth"], len(tree_actions))
            value, outcome = sample["value"], sample["outcome"]
            root.update(value, outcome)
            node = root
            for action in tree_actions:
                if action not in node.children:
                    node.children[action] = Node()
                node = node.children[action]
                node.update(value, outcome)
            first = root.children[tree_actions[0]]
            samples.append(sample)
            first.last_breakdown = dict(value=value, **breakdown)
            first_terminal = sample["first_macro_terminal"]
            if first_terminal and first_terminal["reason"] in TERMINAL_FAILURES:
                first.first_macro_failures[first_terminal["reason"]] += 1
                first.first_failure = first_terminal
            elif outcome in TERMINAL_FAILURES:
                first.later_failures[outcome] += 1
            times["tree"] += perf_counter() - start
    except ForkDeadline:
        expired = True
    except (TraCIException, FatalTraCIError, OSError, RuntimeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        if worker is not None:
            worker.env.close()
    expired |= deadline is not None and perf_counter() >= deadline
    backup_rows = None
    backup_report = None
    if config.backup is not None and not (preterminal or expired or error):
        backup_start = perf_counter()
        backup_times, backup_counts = Counter(), Counter()
        probe_seconds = []

        def probe(action, backup):
            probe_start = perf_counter()

            def evaluate(collector):
                start = perf_counter()
                result = probe_backup(collector, action, backup, config.backup, deadline)
                return result, perf_counter() - start

            if fork is None:
                restored = restore_root(worker, live, history, expected, backup_times, backup_counts)
                backup_counts["future_calls"] += 1
                evidence, elapsed = evaluate(restored)
            else:
                backup_counts["future_calls"] += 1
                evidence, elapsed = fork.run(evaluate, deadline)
            backup_times["rollout"] += elapsed
            backup_counts["predicted_steps"] += evidence["first_steps"] + evidence["backup_steps"]
            probe_seconds.append(perf_counter() - probe_start)
            return evidence

        calls = None
        reopening = []
        safety_options = {}
        if root_override is not None and len(root_override) < len(root_legal):
            safety_options = dict(candidates=root_override, reopening=reopening)
        try:
            action, fallback, backup_rows, calls = safety_root(root, root_legal, config, probe,
                                                              audit=audit_safety, deadline=deadline, **safety_options)
        except ForkDeadline:
            expired = True
        except (TraCIException, FatalTraCIError, OSError, RuntimeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            if worker is not None:
                worker.env.close()
        backup_report = dict(decision_probes=calls, audit=audit_safety, seconds=perf_counter() - backup_start,
                             decision_probe_seconds=None if calls is None else sum(probe_seconds[:calls]),
                             audit_probe_seconds=None if calls is None else sum(probe_seconds[calls:]),
                             **{key: backup_counts[key] for key in SEARCH_COUNTS},
                             **{f"{key}_seconds": backup_times[key] for key in SEARCH_TIMES})
        if collect:
            backup_report["reopened"] = bool(reopening)
    start = perf_counter()
    if live is not None and expected is not None and root_state(live) != expected:
        raise RuntimeError("The driving state changed during isolated search")
    times["validation"] += perf_counter() - start
    start = perf_counter()
    expired |= deadline is not None and perf_counter() >= deadline
    if expired:
        action, fallback = None, None
    elif preterminal:
        action, fallback = FALLBACK, "terminal_before_decision"
    elif error:
        action, fallback = (None if config.backup is not None else FALLBACK), "prediction_error"
    elif config.backup is None:
        action, fallback = select_root(root, config.root_selection, config.action_order)
    actions = summary_rows(root, root_legal)
    if backup_rows is not None:
        for row in actions:
            row["safety"] = backup_rows[row["action"]]
        backup_report["status_counts"] = dict(Counter(row["safety"]["status"] for row in actions))
        backup_report["selected_status"] = backup_rows[action]["status"] if action is not None else None
    unvisited = [a for a in root_legal if a not in root.children]
    times["tree"] += perf_counter() - start
    return action, dict(iterations=root.visits, requested_iterations=config.iterations, fallback=fallback, error=error,
                        computation_limit=expired, depth=counts["depth"], legal_count=len(root_legal),
                        **({"backup_safety": backup_report} if config.backup is not None else {}),
                        **({"root_hash": expected} if collect else {}),
                        **({"fork": fork.metrics()} if fork is not None else {}),
                        unvisited=unvisited, first_expansion_order=list(root.children), simulations=samples,
                        **{key: counts[key] for key in SEARCH_COUNTS},
                        **{f"{key}_seconds": times[key] for key in SEARCH_TIMES},
                        seconds=perf_counter() - started, actions=actions)


def make_worker(config, route_hash, binary, folder, *, reload=False, lateral_recovery=False, driving_evaluation=None,
                libsumo=False):
    env = J2ImplicitRewardEnv(config, binary, folder, route_sha256=route_hash, lateral_recovery=lateral_recovery,
                              driving_evaluation=driving_evaluation)
    env.j2_world.reload_on_reset = reload
    env.j2_world.use_libsumo = libsumo
    # Hashed inputs keep the same XML parsing options when TraCI reloads SUMO.
    env.j2_world.skip_schema_validation = True
    return J2Collector(env)


def jsonl(stream, row):
    started = perf_counter()
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()
    return perf_counter() - started


def run_episode(config, route_hash, binary, folder, settings, search_seed, cutoff, backend, wall_limit=None, *,
                lateral_recovery=False, search_workers=1, driving_evaluation=False, guidance=None,
                experience_seed=None, development=False):
    if search_workers != 1 and (settings.backup is not None or settings.root_selection != "visits"):
        raise ValueError("V3 driving variants require serial search")
    use_fork = backend == "fork"
    if use_fork and not supports_fork(settings, development=development):
        raise ValueError("Fork episodes require frozen serial V3-B settings")
    if guidance is not None:
        from src.j2_mcts_rl import MacroReward, experience, observe

        if experience_seed is None or experience_seed in FORMAL_SEEDS or not supports_fork(settings, development=True):
            raise ValueError("Experience requires serial V3-B and a development seed")
    start = perf_counter()
    deadline = None if wall_limit is None else start + wall_limit
    driving = DrivingEvaluation(folder / "driving") if driving_evaluation else None
    live = make_worker(config, route_hash, binary, folder / "live", lateral_recovery=lateral_recovery,
                       driving_evaluation=driving, libsumo=use_fork)
    env = live.env
    worker = parallel = None
    if not use_fork and search_workers == 1:
        worker = make_worker(config, route_hash, binary, folder / "search", reload=backend == "reload",
                             lateral_recovery=lateral_recovery)
    elif not use_fork:
        from src.j2_mcts_parallel import ParallelSearch

        parallel = ParallelSearch(config, route_hash, binary, folder / "search", search_workers,
                                  reload=backend == "reload", lateral_recovery=lateral_recovery)
    runtime = env.j2_world.runtime
    history = []
    decisions = []
    term = None
    error = None
    computation_cutoff = False
    rng = Random(search_seed)
    try:
        start_reset = perf_counter()
        live.reset()
        runtime["reset_seconds"] = perf_counter() - start_reset
        vehicle = env.world.conn.vehicle
        sim = env.world.conn.simulation
        runtime.update(insertion_time=sim.getTime(), insertion_lane=vehicle.getLaneID(EGO),
                       insertion_speed=vehicle.getSpeed(EGO), termination_version=env.termination_version,
                       speed_mode=vehicle.getSpeedMode(EGO), lane_mode=vehicle.getLaneChangeMode(EGO),
                       max_active_steps=env.max_active_steps, stalled_block_grace_s=env.stalled_block_grace_s,
                       background_default_car_follow=sim.getOption("default.carfollowmodel"),
                       background_lane_change_model="SL2015 (0.8 m sublanes; archived vTypes use default)")
        namespace = env.controllers[EGO].execution._episode_id
        initial = sample(env)
        route = RouteCost(env) if guidance is not None else None
        experience_file = (folder / "experience.jsonl").open("x") if guidance is not None else nullcontext()
        pending = None
        obs = None
        with ((folder / "steps.jsonl").open("x") as steps,
              (folder / "decisions.jsonl").open("x") as log_stream,
              (folder / "log-timing.jsonl").open("x") as log_timing,
              experience_file as experience_stream):
            while term is None and (cutoff is None or len(decisions) < cutoff):
                if deadline is not None and perf_counter() >= deadline:
                    computation_cutoff = True
                    break
                options = {}
                if guidance is not None:
                    started_decision = perf_counter()
                    root_legal = legal_actions(env, settings.action_order)
                    if obs is None:
                        obs = observe(env, root_legal, settings.action_order, route)
                    plan = guidance.plan(obs, root_legal, settings.action_order)
                    preferred = plan.search_actions(guidance.mode, root_legal)
                    options = dict(root_override=None if preferred == root_legal else preferred, collect=True,
                                   development=development)
                elif development:
                    options = dict(development=True)
                if parallel is None:
                    fork = ForkRollouts(live, folder) if use_fork else None
                    action, row = search(env, worker, history, settings, rng, deadline=deadline, fork=fork, **options)
                else:
                    action, row = parallel.search(env, history, settings, rng, deadline=deadline)
                decision = dict(step=env.active_steps[EGO], time_s=sim.getTime(),
                                route_node=env._route_lane_position(EGO), selected=action, **row)
                timing = Counter(execution_seconds=0., step_log_seconds=0.)
                if action is not None:
                    reward = MacroReward() if guidance is not None else None
                    executed, term = advance_macro(live, action, history=history, timing=timing, live_reward=reward,
                                            write_step=lambda data: jsonl(steps, normalize_ids(data, namespace)))
                decision.update(timing, terminal=term, applied=action is not None)
                if guidance is not None and action is not None:
                    if executed:
                        successor = None if term else observe(env, legal_actions(env), settings.action_order, route)
                        if pending is not None:
                            jsonl(experience_stream, pending[0])
                        elapsed = perf_counter() - started_decision
                        pending = (experience(experience_seed, guidance, settings.action_order, obs,
                                              successor, plan, decision, reward, elapsed), reward)
                        obs = successor
                    elif term and pending is not None:
                        # The collector attributes a pre-action terminal to the preceding applied control.
                        record, previous_reward = pending
                        previous_reward.merge(reward)
                        record.update(terminal_reason=term["reason"], reward=previous_reward.record(),
                                      next_observation=None, next_legal_mask=(False,) * len(ACTION_ORDER))
                log_seconds = jsonl(log_stream, decision)
                jsonl(log_timing, dict(step=decision["step"], decision_log_seconds=log_seconds))
                decision["decision_log_seconds"] = log_seconds
                decisions.append(decision)
                if action is None:
                    if row["error"]:
                        raise RuntimeError(row["error"])
                    computation_cutoff = True
                    break
            if pending is not None:
                jsonl(experience_stream, pending[0])
        record = episode_metrics(folder / "steps.jsonl", initial)
        if driving is not None and term is not None:
            manifest, = driving.output.glob("episode-*/manifest.json")
            metadata = json.loads(manifest.read_text())
            with gzip.open(manifest.with_name("maneuvers.jsonl.gz"), "rt") as stream:
                maneuvers = [json.loads(line) for line in stream]
            record.update(stable_lane_changes=metadata["events"].get("completed", 0),
                          confirmed_passes=sum(row["passed"] for row in maneuvers), driving_evidence=str(manifest))
    except (TraCIException, FatalTraCIError, RuntimeError, OSError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"
        (folder / "error.log").write_text(traceback.format_exc())
        record = {}
    finally:
        try:
            if worker is not None:
                worker.env.close()
            if parallel is not None:
                parallel.close()
        finally:
            env.close()
    prediction_times = sorted(r["seconds"] for r in decisions)
    timings = dict(mean_s=mean(prediction_times), median_s=median(prediction_times),
                   p95_s=prediction_times[ceil(len(prediction_times) * .95) - 1],
                   max_s=prediction_times[-1]) if prediction_times else {}
    timings.update({key: sum(row[key] for row in decisions) for key in (
        *(f"{kind}_seconds" for kind in SEARCH_TIMES), "execution_seconds",
        "step_log_seconds", "decision_log_seconds")})
    if search_workers > 1:
        timings["search_time_basis"] = "sum_of_concurrent_worker_times"
    safety_summary = {}
    if settings.backup is not None:
        safety_records = [row["backup_safety"] for row in decisions if row["backup_safety"] is not None]
        statuses = Counter()
        for row in safety_records:
            statuses.update(row.get("status_counts", {}))
        safety_summary = dict(backup_safety=dict(
            roots=len(safety_records), candidates=sum(statuses.values()), status_counts=dict(statuses),
            applied_status_counts=dict(Counter(row["backup_safety"]["selected_status"] for row in decisions
                                               if row["applied"] and row["backup_safety"] is not None)),
            seconds=sum(row["seconds"] for row in safety_records),
            **{key: sum(row[key] for row in safety_records) for key in SEARCH_COUNTS},
        ))
    result = dict(condition=CONDITION, runtime=runtime, search_seed=search_seed, search=settings.manifest(),
                  cutoff=cutoff, terminal=term, disposition=("Runtime Error" if error else term["reason"] if term
                                                            else "Computation Cutoff" if computation_cutoff
                                                            else "Diagnostic Cutoff"), error=error, wall_limit_s=wall_limit,
                  wall_seconds=perf_counter() - start, active_steps=len(history), duration_s=len(history) * DT,
                  travel_time_s=len(history) * DT if term and term["reason"] == "Arrived" else None,
                  decisions=len(decisions), restore=backend, search_workers=search_workers, decision_times=timings,
                  fallback_counts=dict(Counter(r["fallback"] for r in decisions if r["fallback"])),
                  applied_decisions=sum(r["applied"] for r in decisions),
                  all_root_actions_visited=sum(not r["unvisited"] for r in decisions),
                  **{key: sum(r[key] for r in decisions) for key in SEARCH_COUNTS}, action_metrics=record,
                  **safety_summary)
    if use_fork:
        from resource import RUSAGE_SELF, getrusage

        records = [decision["fork"] for decision in decisions]
        fork_stats = {name: sum(row[name] for row in records) for name in ("started", "reaped", "failed")}
        fork_stats.update(child_peak_rss_kib=max((row["child_peak_rss_kib"] for row in records), default=0),
                          parent_peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)
        for key in ("ready_seconds", "overhead_seconds"):
            values = sorted(value for row in records for value in row[key])
            if values:
                fork_stats[key] = dict(mean=mean(values), p50=median(values),
                                       p95=values[ceil(len(values) * .95) - 1], max=values[-1])
        result["fork"] = fork_stats
    write_json(folder / "summary.json", result)
    return result


def episode_metrics(path, initial):
    with path.open() as stream:
        records = [json.loads(row) for row in stream]
    acted = [row for row in records if row["advanced"]]
    trace = [initial] + [row["trajectory"] for row in acted]
    intents = [row["intent"] for row in acted if row["intent"]["lateral_decision_due"]]
    execution = Counter(event["event"] for row in records for event in row["events"])
    ttc = [pair["ttc_s"] for frame in trace for pair in frame["lanes"].get("current", {}).get("front") or ()
           if pair["ttc_s"] is not None]
    connections = topology_transitions(trace)
    speeds = [row["speed_before_mps"] for row in acted]
    return dict(requested=sum(bool(intent["actor_direction"]) for intent in intents),
                submitted=execution["submitted"], overwritten=execution["overwritten"],
                deduplicated=sum(row["disposition"].startswith("duplicate_") for row in intents),
                physical_completed=execution["completed"], connections=connections,
                effective=None, effectiveness_status="LC/KEEP counterfactual not recorded",
                mean_speed_mps=mean(speeds) if speeds else None,
                min_current_front_ttc_s=min(ttc, default=None), measurable_current_front_ttc_frames=len(ttc),
                current_front_ttc_below_1_5_s=sum(value < 1.5 for value in ttc) * DT,
                current_front_ttc_below_1_0_s=sum(value < 1. for value in ttc) * DT,
                collision_frames=sum(EGO in frame["collisions"] for frame in trace),
                emergency_braking_frames=sum(EGO in frame["emergency_stops"] for frame in trace))


def profile(config, route_hash, binary, folder, settings, search_seed, backend, iterations_by_root, *,
            lateral_recovery=False):
    """Measure independent roots reached by a scripted prefix on a development seed."""
    live = make_worker(config, route_hash, binary, folder / "reference", lateral_recovery=lateral_recovery)
    worker = make_worker(config, route_hash, binary, folder / "search", reload=backend == "reload",
                         lateral_recovery=lateral_recovery)
    rng = Random(search_seed)
    history = []
    seen = {}
    terminal = None
    started = perf_counter()
    try:
        live.reset()
        env = live.env
        while terminal is None and len(history) < 1500 and "exit" not in seen:
            row = sample(env)
            ego = row["ego"]
            state = env.control_state(EGO)
            front = row["lanes"]["current"]["front"] or ()
            name = None
            if "following" not in seen and any(0 < (item["net_gap_m"] or 0) <= 60 for item in front):
                name = "following"
            if "moving" not in seen and state.physical_phase == "moving":
                name = "moving"
            if "exit" not in seen and ego["road"] == "E77" and ego["lane_remaining_m"] <= 120.:
                name = "exit"
            if name:
                budget = replace(settings, iterations=iterations_by_root[name])
                action, measurement = search(env, worker, history, budget, rng)
                seen[name] = dict(step=len(history), selected=action, ego=ego, lanes=row["lanes"],
                                  control=asdict(state), **measurement)
                log_started = perf_counter()
                write_json(folder / f"{name}.json", dict(measurement=seen[name], prefix=history))
                seen[name]["profile_log_seconds"] = perf_counter() - log_started
                print(name, len(history), measurement["iterations"], round(measurement["seconds"], 3), flush=True)
                if name == "exit":
                    break
            lateral = 0.
            if ("moving" not in seen and ego["road"] == "E76" and ego["lane"] == 0
                    and 300. < ego["lane_remaining_m"] < 630.
                    and state.physical_phase == "idle" and state.request_phase in ("none", "expired")
                    and (0., 5.) in legal_actions(env)):
                lateral = 5.
            _, terminal = advance_macro(live, (reference_acceleration(env), lateral), history=history)
    finally:
        try:
            worker.env.close()
        finally:
            live.env.close()
    result = dict(disposition="Diagnostic Cutoff", restore=backend, cases=seen, terminal=terminal,
                  unreached=sorted(set(PROFILE_ROOTS) - seen.keys()), active_steps=len(history),
                  runtime=live.env.j2_world.runtime, wall_seconds=perf_counter() - started)
    write_json(folder / "summary.json", result)
    return result


def collect_episodes(args, seeds, index_file, source_commit, checkpoint_hash):
    """Schedule independent CLI processes. Only the scheduler owns extra threads."""
    from concurrent.futures import ThreadPoolExecutor

    common = [sys.executable, "-B", "-m", "src.j2_mcts", "--variant", "v3-b",
              "--replay-backend", "fork", "--collect-experience", "--traffic", str(args.traffic),
              "--traffic-index", str(index_file), "--sumo-binary", str(args.sumo_binary),
              "--search-seed", str(args.search_seed), "--rl-mode", args.rl_mode,
              "--rl-top-k", args.rl_top_k, "--rl-explore", str(args.rl_explore)]
    for name, value in (("source-commit", source_commit), ("iterations", args.iterations),
                        ("max-decisions", args.max_decisions), ("max-wall-seconds", args.max_wall_seconds),
                        ("libsumo-path", args.libsumo_path),
                        ("rl-checkpoint", args.rl_checkpoint), ("rl-checkpoint-sha256", checkpoint_hash)):
        if value is not None:
            common.extend((f"--{name}", str(value)))
    if args.development_budget:
        common.append("--development-budget")
    if args.driving_evaluation:
        common.append("--driving-evaluation")

    def run(seed):
        output = args.output / "episodes" / str(seed)
        logfile = args.output / f"episode-{seed}.log"
        with logfile.open("x") as log_stream:
            result = subprocess.run([*common, "--seed", str(seed), "--output", str(output)],
                                    stdout=log_stream, stderr=subprocess.STDOUT, check=False)
        summary = output / str(seed) / "summary.json"
        outcome = json.loads(summary.read_text())["disposition"] if result.returncode == 0 else "Runtime Error"
        return dict(seed=seed, summary=str(summary) if summary.is_file() else None, outcome=outcome,
                    exit_code=result.returncode, log=str(logfile))

    with ThreadPoolExecutor(max_workers=args.episode_workers) as pool:
        return list(pool.map(run, seeds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("traffic", "sumo-binary", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--seed", type=int, action="append")
    target.add_argument("--formal-all", action="store_true")
    parser.add_argument("--variant", choices=("v2", "v3-a", "v3-b", "v3-c"),
                        help="Use the frozen V2 driving protocol and the selected root ablation.")
    parser.add_argument("--iterations", type=int, help="Rollouts per root (20 for driving variants, 30 otherwise).")
    parser.add_argument("--horizon-macros", type=int, default=12, help="Maximum 0.5 s macro actions per trial.")
    parser.add_argument("--rollout", choices=("random", "following"),
                        help="Continuation after tree expansion.")
    parser.add_argument("--search-workers", type=int, choices=(1, 2), default=1,
                        help="Use serial UCT or two independent UCT trees over disjoint root actions.")
    parser.add_argument("--ttc-exposure", action="store_true",
                        help="Penalize accumulated short front TTC within the simulated trajectory.")
    parser.add_argument("--max-decisions", type=int, help="Stop after a short diagnostic, for development seeds only.")
    parser.add_argument("--search-seed", type=int, default=42)
    parser.add_argument("--traffic-index", type=Path, help="Archived manifest, default: TRAFFIC/input-index.json.")
    parser.add_argument("--source-commit", help="Full Git SHA for an archived source tree without Git metadata.")
    parser.add_argument("--replay-backend", choices=("fresh", "reload", "fork"),
                        help="Use TraCI history replay, or a Linux Libsumo fork for each serial V3-B branch.")
    parser.add_argument("--libsumo-path", type=Path, help="Directory containing an existing Libsumo binding.")
    parser.add_argument("--profile", action="store_true",
                        help="Measure three reference states on a development seed; no driving outcome evaluation.")
    parser.add_argument("--profile-iterations", type=int, nargs=3, metavar=("FOLLOWING", "MOVING", "EXIT"))
    parser.add_argument("--max-wall-seconds", type=float, help="Stop driving when the per-episode wall budget is spent.")
    parser.add_argument("--lateral-recovery", action="store_true",
                        help="Allow checked lateral requests after a stale unsettled stationary maneuver.")
    parser.add_argument("--driving-evaluation", action="store_true",
                        help="Record stable changes and measured passes on the real driving instance.")
    parser.add_argument("--rl-mode", choices=("baseline", "shadow", "guided", "pruned"), default="baseline")
    parser.add_argument("--rl-checkpoint", type=Path, help="JSON inference export from the separate DQN trainer.")
    parser.add_argument("--rl-checkpoint-sha256", help=argparse.SUPPRESS)
    parser.add_argument("--rl-top-k", choices=("3", "5", "8", "all"), default="5")
    parser.add_argument("--rl-explore", type=float, default=None,
                        help="Probability of full native-order search at a pruned decision (default 0.10).")
    parser.add_argument("--collect-experience", action="store_true", help="Record development macro transitions.")
    parser.add_argument("--episode-workers", type=int, choices=range(1, 9), default=1,
                        help="Independent episode processes for Fork experience collection.")
    parser.add_argument("--development-budget", action="store_true",
                        help="Allow a different iteration count for development V3-B Fork runs.")
    args = parser.parse_args()
    if args.rl_explore is None:
        args.rl_explore = .1 if args.rl_mode == "pruned" else 0.
    preset = SearchConfig.driving_variant(args.variant) if args.variant else SearchConfig()
    settings = replace(preset, iterations=preset.iterations if args.iterations is None else args.iterations,
                       horizon_macros=args.horizon_macros, rollout=args.rollout or preset.rollout,
                       ttc_exposure=args.ttc_exposure)
    backend = args.replay_backend or ("reload" if args.variant else "fresh")
    if backend == "fork" and (args.variant != "v3-b" or args.profile or args.search_workers != 1
                              or not supports_fork(settings, development=args.development_budget)):
        parser.error("Fork requires serial V3-B settings. Use --development-budget to change only iterations.")
    if args.libsumo_path is not None and backend != "fork":
        parser.error("--libsumo-path applies only to the Fork backend")
    lateral_recovery = args.lateral_recovery or args.variant is not None
    index_file = args.traffic_index or args.traffic / "input-index.json"
    index = json.loads(index_file.read_text())
    if index["tier"] != "Medium":
        parser.error("Use an archived J2 Medium input manifest")
    seeds = tuple(args.seed) if args.seed else FORMAL_SEEDS
    formal = any(seed in FORMAL_SEEDS for seed in seeds)
    collect = args.collect_experience or args.rl_mode != "baseline"
    if formal and (collect or args.development_budget or args.episode_workers > 1):
        parser.error("Formal seeds cannot be used for guidance, experience, or development budgets")
    if (collect or args.development_budget) and (args.variant != "v3-b" or args.profile
                                                or not supports_fork(settings, development=True)
                                                or args.search_workers != 1):
        parser.error("Experience and development budgets require serial V3-B")
    if args.development_budget and backend != "fork":
        parser.error("--development-budget is for V3-B Fork")
    needs_model = args.rl_mode != "baseline"
    if needs_model != bool(args.rl_checkpoint) or (args.rl_checkpoint_sha256 and not needs_model):
        parser.error("Shadow, guided and pruned modes each require one exported Q model")
    if not 0 <= args.rl_explore <= 1 or args.rl_mode != "pruned" and args.rl_explore:
        parser.error("Full-root exploration probability must be in [0,1] and is only for pruned mode")
    if args.episode_workers > 1 and (not collect or backend != "fork"):
        parser.error("Episode parallelism requires V3-B Fork experience collection")
    network = checkpoint_hash = None
    if collect:
        from src.j2_mcts_rl import OBS_VERSION, ExportedQ, Guidance

        if needs_model:
            from hashlib import sha256 as hash_bytes

            checkpoint = args.rl_checkpoint.read_bytes()
            checkpoint_hash = hash_bytes(checkpoint).hexdigest()
            if args.rl_checkpoint_sha256 and checkpoint_hash != args.rl_checkpoint_sha256:
                parser.error("Q inference checkpoint changed after collection was scheduled")
            network = ExportedQ(json.loads(checkpoint), ACTION_ORDER)
    if formal and (index["eval_seeds"] != list(FORMAL_SEEDS) or any(s not in FORMAL_SEEDS for s in seeds)
                   or args.max_decisions is not None or args.profile):
        parser.error("Formal seeds require the frozen holdout manifest and the natural task time limit")
    development_seeds = set(DEV_SEEDS) | (set(index.get("eval_seeds", ())) if args.variant and not formal else set())
    if not formal and not set(seeds) <= development_seeds:
        parser.error(f"Development seeds must come from the preregistered set {DEV_SEEDS}")
    if (len(set(seeds)) != len(seeds) or min(settings.iterations, settings.horizon_macros) < 1
            or (args.max_decisions is not None and args.max_decisions < 1)):
        parser.error("Use distinct seeds and a positive budget")
    if args.profile and args.max_decisions is not None:
        parser.error("Profiling is separate from the closed-loop diagnostic")
    if args.search_workers > 1 and args.variant in ("v3-a", "v3-b", "v3-c"):
        parser.error("V3 driving variants require serial search")
    if args.search_workers > 1 and (args.profile or settings.iterations < len(ACTION_ORDER)):
        parser.error("Parallel driving requires a budget covering all root actions and uses a separate profiling probe")
    if args.max_wall_seconds is not None and (args.profile or not 0 < args.max_wall_seconds < float("inf")):
        parser.error("The per-episode wall budget must be positive and finite and applies only to driving")
    if args.profile_iterations is not None and (not args.profile or min(args.profile_iterations) < 1):
        parser.error("Provide three positive budgets for profiling only")
    profile_iterations = dict(zip(PROFILE_ROOTS, args.profile_iterations or [settings.iterations] * len(PROFILE_ROOTS)))
    inputs = []
    missing = []
    for seed in seeds:
        entry = index["files"].get(str(seed))
        config = args.traffic / "inputs" / "medium" / str(seed) / "episode.sumocfg"
        if not entry or not config.is_file():
            missing.append(f"{seed}: absent manifest entry or {config}")
            continue
        root = ET.parse(config).getroot()
        route = config.parent / root.find("input/route-files").attrib["value"]
        if not route.is_file():
            missing.append(f"{seed}: absent route {route}")
            continue
        if sha256(config) != entry["config_sha256"]:
            raise ValueError(f"Configuration SHA-256 mismatch for {seed}")
        if sha256(route) != entry["route_sha256"] or int(root.find("random_number/seed").attrib["value"]) != seed:
            raise ValueError(f"Route SHA-256 or SUMO seed mismatch for {seed}")
        inputs.append((seed, config, entry["route_sha256"]))
    if missing:
        parser.error("\n".join(missing))
    source_root = Path(__file__).resolve().parents[1]
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source_root, capture_output=True, text=True)
    source_commit = git.stdout.strip() if git.returncode == 0 else args.source_commit
    if args.source_commit and (not re.fullmatch("[a-f0-9]{40}", args.source_commit) or
                               source_commit != args.source_commit):
        parser.error("The full archived Git commit must match the checkout when present")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "manifest.json",
               dict(condition=CONDITION, seeds=seeds, input_index_sha256=sha256(index_file),
                    source_commit=source_commit,
                    source_sha256={str(path.relative_to(source_root)): sha256(path)
                                   for path in sorted((source_root / "src").rglob("*.py"))},
                    restore=backend, variant=args.variant, search_seed=args.search_seed, search=settings.manifest(),
                    lateral_recovery=lateral_recovery, search_workers=args.search_workers,
                    driving_evaluation=args.driving_evaluation,
                    max_wall_seconds=args.max_wall_seconds, profile_iterations=profile_iterations if args.profile else None,
                    action_order=settings.action_order, fallback=FALLBACK, macro_steps=MACRO_STEPS, micro_step_s=DT,
                    **(dict(experience=dict(mode=args.rl_mode, observation_version=OBS_VERSION,
                                            top_k=args.rl_top_k, explore_probability=args.rl_explore,
                                            q_sha256=checkpoint_hash, episode_workers=args.episode_workers))
                       if collect else {})))
    if args.episode_workers > 1:
        results = collect_episodes(args, seeds, index_file, source_commit, checkpoint_hash)
        write_json(args.output / "status.json", results)
        return any(r["outcome"] == "Runtime Error" for r in results)
    results = []
    for seed, config, route_hash in inputs:
        folder = args.output / str(seed)
        folder.mkdir()
        if args.profile:
            row = profile(config, route_hash, args.sumo_binary, folder, settings, args.search_seed,
                          backend, profile_iterations, lateral_recovery=lateral_recovery)
        else:
            guidance = (Guidance(args.rl_mode, None if args.rl_top_k == "all" else int(args.rl_top_k),
                                 network, args.rl_explore, Random(f"{seed}:{args.search_seed}:root-exploration"))
                        if collect else None)
            row = run_episode(config, route_hash, args.sumo_binary, folder, settings, args.search_seed,
                              args.max_decisions, backend, args.max_wall_seconds,
                              lateral_recovery=lateral_recovery, search_workers=args.search_workers,
                              driving_evaluation=args.driving_evaluation, guidance=guidance, experience_seed=seed,
                              development=args.development_budget)
        results.append(dict(seed=seed, summary=str(folder / "summary.json"), outcome=row["disposition"]))
        print(seed, row["disposition"], row["active_steps"], flush=True)
    write_json(args.output / "status.json", results)
    return any(r["outcome"] == "Runtime Error" for r in results)


if __name__ == "__main__":
    raise SystemExit(main())
