"""Live observation, CPU-only Q inference and root experience for V3-B."""

from collections import Counter
from dataclasses import dataclass
from json import loads
from math import hypot, isfinite
from operator import mul
from pathlib import Path
from random import Random

from src.envs.j2_driving_samples import EGO, sample
from src.envs.route_lane_plan import UNREACHABLE_LANE_CHANGES
from src.geometry import driving_axes, world_velocity

OBS_VERSION = "j2_mcts_live_v1"
EXPERIENCE_VERSION = "j2_mcts_macro_v1"
NEIGHBORS = 30
OBS_DIM = 5 + 2 + 8 + 6 * 3 + NEIGHBORS * 5 + 15
WIDTHS = (OBS_DIM, 256, 256, 15)
REQUEST_PHASE = {"none": 0., "live": .33, "expired": .67, "unknown": 1.}
PHYSICAL_PHASE = {"idle": 0., "waiting": .33, "moving": .67, "unknown": 1.}


def scaled(value, scale):
    return min(1., max(-1., value / scale))


def action_mask(action_order, selected):
    return tuple(action in selected for action in action_order)


@dataclass(frozen=True)
class RootObservation:
    values: tuple
    legal: tuple
    signed_changes: int | None
    continuing: bool


def observe(env, legal, action_order, route):
    """Encode only live measurements and static route geometry at the macro boundary."""
    frame = sample(env)
    ego = frame["ego"]
    if ego is None:
        raise RuntimeError("Cannot capture MCTS experience without Ego")
    signed = ego["min_lane_changes_signed"]
    station = route.station.position(ego)
    if station is None:
        raise RuntimeError("Cannot map the live Ego position onto the J2 route")
    ctl = env.control_state(EGO)
    request = ctl.request
    physical = ctl.physical_request
    target = physical or (request if ctl.request_phase in ("live", "unknown") else None)
    legal_mask = action_mask(action_order, legal)
    values = [
        ego["lane_position_m"] / 1000., ego["speed_mps"] / 30., ego["lane"] / 5.,
        ego["route_index"] / 4., float(ego["road"].startswith(":")),
        max(0., route.goal - station) / 1000.,
        (UNREACHABLE_LANE_CHANGES if signed is None else signed) / 5.,
        ctl.lateral_position / 1.6, ctl.lateral_speed,
        REQUEST_PHASE[ctl.request_phase], float(request.direction if request else 0),
        min(1., ctl.remaining_nominal_time or 0.), PHYSICAL_PHASE[ctl.physical_phase],
        (target.target_lane + 1) / 6. if target else 0., float(ctl.recovery_ready),
    ]

    assigned = set()
    for side in ("current", "left", "right"):
        lane = frame["lanes"][side]
        for role in ("front", "rear"):
            entries = lane[role]
            if entries is None:
                values.extend((0., 0., -1.))
                continue
            nearby = [item for item in entries if item["net_gap_m"] is not None and item["net_gap_m"] <= 100.]
            if not nearby:
                status = -1. if any(item["net_gap_m"] is None for item in entries) else 0.
                values.extend((0., 0., status))
                continue
            nearest = min(nearby, key=lambda item: (item["net_gap_m"], item["vehicle_id"]))
            assigned.add(nearest["vehicle_id"])
            values.extend((scaled(nearest["net_gap_m"], 100.), scaled(nearest["relative_speed_mps"], 30.), 1.))

    vehicle = env.world.conn.vehicle
    x, y = ego["xy_m"]
    forward, left = driving_axes(vehicle.getAngle(EGO))
    nearby = []
    for other in vehicle.getIDList():
        if other == EGO or other in assigned:
            continue
        px, py = vehicle.getPosition(other)
        dx, dy = px - x, py - y
        distance = hypot(dx, dy)
        if distance > 50.:
            continue
        longitudinal = dx * forward[0] + dy * forward[1]
        lateral = dx * left[0] + dy * left[1]
        velocity = world_velocity(vehicle.getSpeed(other), vehicle.getAngle(other))
        relative_speed = float(velocity @ forward) - ego["speed_mps"]
        lane = vehicle.getLaneIndex(other) / 5. if vehicle.getRoadID(other) == ego["road"] else -1.
        nearby.append((distance, lateral, longitudinal, other, relative_speed, lane))
    selected = sorted(nearby)[:NEIGHBORS]
    for _, lateral, longitudinal, _, relative_speed, lane in sorted(selected, key=lambda item: item[1:4]):
        values.extend((scaled(longitudinal, 50.), scaled(lateral, 20.), scaled(relative_speed, 30.), lane, 1.))
    values.extend([0.] * (5 * (NEIGHBORS - len(selected))))
    values.extend(legal_mask)
    values = tuple(map(float, values))
    if len(values) != OBS_DIM or not all(map(isfinite, values)):
        raise ValueError("Invalid live MCTS observation")
    return RootObservation(values, legal_mask, signed, ctl.physical_phase != "idle" or ctl.request_phase == "live")


class ExportedQ:
    """Evaluate a published PyTorch MLP using only Python in the simulator."""

    def __init__(self, data, action_order):
        if data["observation_version"] != OBS_VERSION or data["action_order"] != [list(a) for a in action_order]:
            raise ValueError("Q export has a different observation or action contract")
        self.layers = data["layers"]
        if len(self.layers) != len(WIDTHS) - 1:
            raise ValueError("Wrong number of Q layers")
        for (weights, bias), inputs, outputs in zip(self.layers, WIDTHS, WIDTHS[1:]):
            if (len(weights) != outputs or len(bias) != outputs or not all(map(isfinite, bias))
                    or any(len(row) != inputs or not all(map(isfinite, row)) for row in weights)):
                raise ValueError("Invalid exported Q weights")

    @classmethod
    def load(cls, path, action_order):
        return cls(loads(Path(path).read_text()), action_order)

    def __call__(self, values):
        for index, (weights, bias) in enumerate(self.layers):
            values = [sum(map(mul, row, values), offset) for row, offset in zip(weights, bias)]
            if index < len(self.layers) - 1:
                values = [max(0., value) for value in values]
        if not all(map(isfinite, values)):
            raise ValueError("Non-finite Q values")
        return values


@dataclass(frozen=True)
class RootPlan:
    ordered: tuple
    proposed: tuple
    protected: tuple
    scores: tuple | None
    exploratory: bool

    @property
    def recommendation(self):
        return self.ordered[0] if self.scores is not None else None

    def search_actions(self, mode, legal):
        if mode == "guided":
            return self.ordered
        if mode == "pruned" and not self.exploratory:
            return self.proposed
        return legal


@dataclass
class Guidance:
    mode: str
    top_k: int | None
    network: ExportedQ | None
    explore_probability: float
    rng: Random

    def plan(self, obs, legal, action_order):
        if self.network is None:
            return RootPlan(legal, legal, (), None, False)
        scores = tuple(self.network(obs.values))
        ordered = tuple(sorted(legal, key=lambda action: -scores[action_order.index(action)]))
        direction = 5. if (obs.signed_changes or 0) > 0 else -5. if obs.signed_changes else 0.
        protected = tuple(action for action in legal if action == (-4., 0.)
                          or (obs.continuing and action[1] == 0. and action[0] in (-2., 0.))
                          or (direction and action[1] == direction and action[0] in (-4., 0.)))
        kept = set(ordered[:self.top_k]) | set(protected)
        proposed = tuple(action for action in ordered if action in kept)
        exploratory = self.mode == "pruned" and self.rng.random() < self.explore_probability
        return RootPlan(ordered, proposed, protected, scores, exploratory)


class MacroReward:
    """Record realized microstep rewards and unweighted reward inputs."""

    def __init__(self):
        self.total = 0.
        self.components = Counter()
        self.elapsed_s = 0.
        self.front_risk_s = 0.
        self.first_control = None

    def observe(self, result, dt):
        self.total += result.reward
        self.components.update({key: value for key, value in result.info["reward_components"].items()
                                if key != "reward_total"})
        if result.advanced:
            if self.first_control is None:
                control = result.info["control_trace"]
                intent = result.info["lateral_control_intent"]
                self.first_control = dict(acceleration_mps2=control["commanded_acceleration_mps2"],
                                          lateral_disposition=intent["disposition"],
                                          submitted_target_lane=intent["submitted_target_lane"])
            self.elapsed_s += dt
            ttc = result.info["implicit_reward_state"]["front"]["ttc_s"]
            if ttc is not None:
                self.front_risk_s += dt * max(0., 1. - ttc / 1.5)

    def merge(self, other):
        self.total += other.total
        self.components.update(other.components)
        self.elapsed_s += other.elapsed_s
        self.front_risk_s += other.front_risk_s

    def record(self):
        return dict(sum=self.total, components=dict(self.components), elapsed_s=self.elapsed_s,
                    front_risk_s=self.front_risk_s)


def experience(seed, guidance, action_order, obs, successor, plan, decision, reward, decision_seconds):
    applied = action_order.index(decision["selected"])
    searched = plan.search_actions(guidance.mode, tuple(a for a, legal in zip(action_order, obs.legal) if legal))
    search_mask = action_mask(action_order, searched)
    by_action = {item["action"]: item for item in decision["actions"]}
    roots = [by_action.get(action, {}) for action in action_order]
    return dict(version=EXPERIENCE_VERSION, observation_version=OBS_VERSION, sumo_seed=seed,
                step=decision["step"], root_hash=decision["root_hash"],
                mode=guidance.mode, observation=obs.values, legal_mask=obs.legal,
                next_observation=None if successor is None else successor.values,
                next_legal_mask=(False,) * len(action_order) if successor is None else successor.legal,
                candidate_mask=action_mask(action_order, plan.proposed),
                search_mask=search_mask, protected_mask=action_mask(action_order, plan.protected),
                pruned_mask=tuple(legal and not included
                                  for legal, included in zip(obs.legal, search_mask)),
                exploratory=plan.exploratory, safety_reopened=decision["backup_safety"]["reopened"],
                visits=[item.get("visits", 0) for item in roots], mcts_q=[item.get("q") for item in roots],
                safety=[item.get("safety") for item in roots],
                recommendation=None if plan.recommendation is None else action_order.index(plan.recommendation),
                network_q=plan.scores, executed_action=applied, first_control=reward.first_control, reward=reward.record(),
                terminal_reason=decision["terminal"]["reason"] if decision["terminal"] else None,
                depth=decision["depth"], iterations=decision["iterations"],
                backup_probes=decision["backup_safety"]["decision_probes"],
                decision_seconds=decision_seconds)
