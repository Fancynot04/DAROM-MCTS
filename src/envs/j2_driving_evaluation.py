"""Independent request, physical event and overtaking evaluation for J2."""

from collections import Counter
from dataclasses import asdict, dataclass
import gzip
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

from .j2_driving_samples import EGO, sample


@dataclass(frozen=True)
class DrivingEvaluation:
    output: Path
    before_s: float = 2.0
    after_s: float = 2.0

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in (self.before_s, self.after_s)):
            raise ValueError("Driving evaluation windows must be finite and positive")


def lane_key(ego):
    return (ego["route_index"], ego["lane_id"]) if ego else None


def front_leader(frame):
    entries = frame["lanes"].get("current", {}).get("front") or ()
    return entries[0] if entries else None


def lane_state(frame, road, lane):
    if frame["ego"] and frame["ego"]["road"] == road:
        return next((value for value in frame["lanes"].values()
                     if value["exists"] and value["index"] == lane), None)
    return None


class Overtake:
    """Follow one observed leader until proven clearance, return or loss of evidence."""

    def __init__(self, identifier, request, frame, leader):
        ego = frame["ego"]
        self.origin = lane_key(ego)
        self.departed = False
        self.crossed_from_origin = False
        self.return_ambiguous = False
        self.row = dict(maneuver_id=identifier, original_road=ego["road"], original_lane=ego["lane_id"],
                        original_leader_id=leader, start_time=frame["time"], start_position=ego,
                        request_ids=[request], event_ids=[], status="Candidate", passed=False, returned=False,
                        passed_time=None, clearance_at_pass_m=None, end_time=None, end_reason=None,
                        return_mapping_unknown=False, history=[dict(time=frame["time"], status="Candidate")])

    def status(self, status, time, reason=None):
        self.row["status"] = status
        self.row["history"].append(dict(time=time, status=status, reason=reason))
        if reason:
            self.row.update(end_time=time, end_reason=reason)

    def stop(self, time, reason, *, unknown=False):
        status = "Passed without Return" if self.row["passed"] else "Unknown" if unknown else "Interrupted"
        self.status(status, time, reason)

    def observe(self, frame, previous, event_updates, plan):
        row = self.row
        ego, prior = frame["ego"], previous["ego"]
        time = frame["time"]
        if ego is None:
            return
        current = lane_key(ego)
        if prior and prior["road"] != ego["road"]:
            prev_key = lane_key(prior)
            if plan.forward_passage(prev_key, current) is None:
                self.stop(time, "ego_connection_unverified", unknown=True)
                return
            if self.origin and current[0] > self.origin[0]:
                links = plan.passage_links.get(self.origin, {})
                targets = {target for target, _ in links}
                self.origin = (current[0], next(iter(targets))) if (
                    current[0] == self.origin[0] + 1 and len(targets) == 1) else None
            if self.origin is None or (self.crossed_from_origin and current == self.origin):
                self.return_ambiguous = row["return_mapping_unknown"] = True
                if not row["passed"]:
                    self.stop(time, "return_lane_mapping_unknown", unknown=True)
                    return

        completed = [event for event in event_updates if event["event"] == "completed"]
        interrupted = [event for event in event_updates if event["event"] == "interrupted"]
        uncertain = [event for event in event_updates if event["event"] in ("uncertain", "unknown")]
        if uncertain or frame["control"]["physical_phase"] == "unknown":
            self.stop(time, "physical_attribution_unknown", unknown=True)
            return
        if (self.origin and current != self.origin and prior and prior["road"] == ego["road"]
                and lane_key(prior) == self.origin and set(frame["event_ids"]).intersection(row["event_ids"])):
            self.crossed_from_origin = True
        if completed and self.origin and not self.return_ambiguous:
            if current == self.origin and self.crossed_from_origin:
                row["returned"] = True
                self.status("Passed and Returned" if row["passed"] else "Interrupted", time,
                            "returned_after_pass" if row["passed"] else "returned_before_pass")
                return
            if current != self.origin:
                self.departed = True
                self.crossed_from_origin = True

        other = frame["vehicles"].get(row["original_leader_id"])
        if other is None:
            self.stop(time, "original_leader_unavailable", unknown=True)
            return
        # Comparing two front-bumper positions is meaningful only on the same
        # external road. A legal transition alone supplies no common coordinate.
        if (self.departed and current != self.origin and not self.return_ambiguous
                and ego["road"] == other["road"] and not ego["road"].startswith(":")):
            clearance = ego["lane_position_m"] - ego["length_m"] - other["lane_position_m"]
            frame["overtake_clearance_m"] = clearance
            if clearance > 0 and not row["passed"]:
                row.update(passed=True, passed_time=time, clearance_at_pass_m=clearance)
                self.status("Passed", time)
        if not row["passed"] and other["road"] not in plan.route and not other["road"].startswith(":"):
            self.stop(time, "original_leader_left_route", unknown=True)
        elif interrupted and interrupted[-1]["reason"] in ("returned_to_source", "settled_in_other_lane"):
            self.stop(time, interrupted[-1]["reason"], unknown=interrupted[-1]["reason"] == "settled_in_other_lane")


class DrivingRecorder:
    def __init__(self, config, env):
        self.config = config
        self.plan = env.route_lane_plans[EGO]
        self.frames, self.decisions, self.raw_events = [], [], []
        self.requests, self.events, self.maneuvers = {}, {}, []
        self.anonymous_motion = []
        self.maneuver = None
        self.episode_id = None
        self.runtime = dict(env.j2_world.runtime)
        self.runtime["max_active_steps"] = env.max_active_steps
        self.merge_completed = False
        self.post = None
        self._append(sample(env), env, ())

    def _append(self, frame, env, updates):
        state = env.control_state(EGO)
        frame["control"] = asdict(state)
        frame["event_id"] = env.controllers[EGO].execution.motion_event_id
        frame["event_ids"] = list(dict.fromkeys(
            event["event_id"] for event in updates if event["event_id"]
        ))
        if frame["event_id"] and frame["event_id"] not in frame["event_ids"]:
            frame["event_ids"].append(frame["event_id"])
        frame["request_ids"] = list(dict.fromkeys(
            [event["request_id"] for event in updates]
            + [request.request_id for request in (state.request, state.physical_request) if request]
        ))
        ego = frame["ego"]
        if ego:
            # Follow the existing merge evidence independently of reward state.
            self.merge_completed |= ego["road"] == "E76" or (
                ego["road"] == "E75" and ego["lane"] > 0 and ego["merge_lateral_clearance"])
            ego["merge_completed"] = self.merge_completed
        self.frames.append(frame)

    def after_simulation(self, env, collisions, arrivals, emergency_stops):
        previous = self.frames[-1]
        watch = set()
        leader = front_leader(previous)
        if leader and previous["control"]["lateral_decision_due"]:
            watch.add(leader["vehicle_id"])
        if self.maneuver:
            watch.add(self.maneuver.row["original_leader_id"])
        self.post = sample(env, watch, collisions=collisions, arrivals=arrivals, emergency_stops=emergency_stops)

    def record(self, env, info, done):
        pre = self.frames[-1]
        post, self.post = self.post, None
        updates = info["lateral_control_events"]
        intent = info["lateral_control_intent"]
        if intent is not None:
            trace = info["control_trace"]
            pre["action"] = dict(raw=intent["raw_action"], effective=[
                intent["raw_action"][0], intent["raw_action"][1] if intent["lateral_decision_due"] else 0.0],
                acceleration_command_mps2=trace["commanded_acceleration_mps2"],
                lane_command_target=trace["lane_request_target"], lane_command_duration_s=trace["lane_request_duration_s"])
            if intent["lateral_decision_due"]:
                self.decisions.append(dict(frame_index=len(self.frames) - 1, **intent))
        self.raw_events.extend(updates)
        for update in updates:
            self._link(update, pre)
        pre["step_outcome"] = dict(advanced=intent is not None, simulation_time=info["simulation_time"],
                                   terminal_reason=info["terminal_reason"])
        if post is not None:
            self._append(post, env, updates)
            self._observe_anonymous(post, pre, done)
            if self.maneuver:
                post["maneuver_id"] = self.maneuver.row["maneuver_id"]
                relevant = [event for event in updates if event["event_id"] in self.maneuver.row["event_ids"]]
                self.maneuver.observe(post, pre, relevant, self.plan)
                post["maneuver_status"] = self.maneuver.row["status"]
                if self.maneuver.row["end_reason"]:
                    self.maneuver = None
        if done:
            self.finish(info["terminal_reason"], info["simulation_time"])

    def _link(self, update, pre):
        request_id, event_id = update["request_id"], update["event_id"]
        kind = update["event"]
        if kind == "submitted":
            self.episode_id = request_id.split(":")[0]
            self.requests[request_id] = dict(update, decision_frame=len(self.frames) - 1,
                                             event_ids=[], maneuver_id=None, lifecycle=[])
            leader = front_leader(pre)
            ego = pre["ego"]
            if (self.maneuver is None and ego and ego["settled"] and pre["control"]["physical_phase"] == "idle"
                    and leader and leader["net_gap_m"] is not None and leader["net_gap_m"] >= 0):
                candidate = pre["vehicles"].get(leader["vehicle_id"])
                if candidate and ego["road"] == candidate["road"] and ego["lane_id"] == candidate["lane_id"]:
                    self.maneuver = Overtake(f"{self.episode_id}:o{len(self.maneuvers) + 1}", request_id, pre,
                                             leader["vehicle_id"])
                    self.maneuvers.append(self.maneuver.row)
            if self.maneuver:
                row = self.maneuver.row
                self.requests[request_id]["maneuver_id"] = row["maneuver_id"]
                if request_id not in row["request_ids"]:
                    row["request_ids"].append(request_id)
            if pre["event_id"] in self.events:
                self._connect(self.events[pre["event_id"]], request_id, "submitted_during_motion")
        request = self.requests[request_id]
        request["lifecycle"].append(update)
        if kind in ("overwritten", "expired", "cleared") and self.maneuver:
            row = self.maneuver.row
            if row["status"] == "Candidate" and kind == "expired" and request_id == row["request_ids"][-1]:
                self.maneuver.stop(update["time"], "request_expired_without_observed_motion")
                self.maneuver = None
        if kind == "started":
            ego = pre["ego"]
            initial = self.frames[request["decision_frame"]]
            leader = front_leader(initial)
            maneuver_id = None
            if self.maneuver and request_id in self.maneuver.row["request_ids"]:
                row = self.maneuver.row
                row["event_ids"].append(event_id)
                maneuver_id = row["maneuver_id"]
                if row["status"] == "Candidate":
                    self.maneuver.status("Passing", update["time"])
            self.events[event_id] = dict(event_id=event_id, maneuver_id=maneuver_id, request_ids=[],
                                         request_links=[], decision_time=request["time"], start_time=update["time"],
                                         end_time=None, event_status="moving", stage=None,
                                         source_lane=dict(road=update["road"], lane=update["source_lane"]),
                                         target_lane=dict(road=update["road"], lane=update["target_lane"]),
                                         pre_motion_lane=lane_key(ego), original_leader_id=leader["vehicle_id"] if leader else None,
                                         expected_gain=None, realized_gain=None, lane_change_type=None,
                                         unknown_reason=None, first_frame=len(self.frames))
        if event_id is None:
            return
        event = self.events[event_id]
        self._connect(event, request_id, "physical_owner")
        related = update["related_request_id"]
        if kind == "direction_changed" and related:
            self._connect(event, related, "observed_reversal_context")
        if kind == "uncertain":
            event["unknown_reason"] = update["reason"]
        if kind in ("completed", "interrupted", "unknown"):
            event.update(end_time=update["time"], event_status=kind, end_reason=update["reason"],
                         last_frame=len(self.frames) if self.post_frame_matches(update, pre) else len(self.frames) - 1)
            if kind == "unknown":
                event["unknown_reason"] = update["reason"]

    @staticmethod
    def post_frame_matches(update, pre):
        return update["time"] > pre["time"] + 1e-6

    def _connect(self, event, request_id, relation):
        request = self.requests[request_id]
        link = dict(request_id=request_id, relation=relation)
        if link not in event["request_links"]:
            event["request_links"].append(link)
        if request_id not in event["request_ids"]:
            event["request_ids"].append(request_id)
            request["event_ids"].append(event["event_id"])

    def _observe_anonymous(self, frame, previous, done):
        reason = frame["control"]["uncertainty_reason"]
        ego, prior = frame["ego"], previous["ego"]
        if (done and ego and prior and ego["road"] == prior["road"] and previous.get("action")
                and (abs(ego["lateral_speed_mps"]) > 1e-6 or ego["lane"] != prior["lane"])):
            reason = "terminal_motion_without_executor_event"
        if reason in ("unattributed_lateral_motion", "terminal_motion_without_executor_event") and not frame["event_ids"]:
            if not self.anonymous_motion or self.anonymous_motion[-1]["end_time"] is not None:
                self.anonymous_motion.append(dict(event_id=None, event_status="unknown", unknown_reason=reason,
                                                  start_time=frame["time"], end_time=None))
            frame["unattributed_motion"] = len(self.anonymous_motion)
        elif self.anonymous_motion and self.anonymous_motion[-1]["end_time"] is None:
            self.anonymous_motion[-1]["end_time"] = frame["time"]

    def finish(self, reason, time=None):
        if not self.frames:
            return
        last = self.frames[-1]
        time = last["time"] if time is None else time
        if self.maneuver:
            unknown = self.maneuver.row["status"] == "Passing" and (
                last["ego"] is None or last.get("overtake_clearance_m") is None
                and last["ego"]["road"].startswith(":"))
            self.maneuver.stop(time, reason, unknown=unknown)
        if self.anonymous_motion and self.anonymous_motion[-1]["end_time"] is None:
            self.anonymous_motion[-1].update(end_time=time, end_reason=reason)
        for event in self.events.values():
            if event["end_time"] is None:
                event.update(end_time=time, event_status="unfinished", end_reason=reason,
                             last_frame=len(self.frames) - 1)
            elif event["event_status"] == "interrupted" and event["end_reason"] == reason:
                event["event_status"] = "unfinished"
            event.update(event_statistics(self.frames, event, self.config, self.runtime["step_s"]))

        output = Path(self.config.output)
        output.mkdir(parents=True, exist_ok=True)
        folder = Path(mkdtemp(prefix="episode-", dir=output))
        for name, rows in (("trajectory", self.frames), ("decisions", self.decisions),
                           ("execution", self.raw_events), ("requests", self.requests.values()),
                           ("events", self.events.values()), ("maneuvers", self.maneuvers),
                           ("unattributed", self.anonymous_motion)):
            with gzip.open(folder / f"{name}.jsonl.gz", "wt", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        meta = dict(schema="j2_driving_evaluation_v1", runtime=self.runtime, terminal_reason=reason,
                    end_time=time, frames=len(self.frames), decisions=len(self.decisions), requests=len(self.requests),
                    events=Counter(row["event_status"] for row in self.events.values()),
                    maneuvers=Counter(row["status"] for row in self.maneuvers),
                    event_unknown_reasons=Counter(row["unknown_reason"] for row in self.events.values()
                                                  if row["unknown_reason"]),
                    unattributed_segments=len(self.anonymous_motion),
                    control_uncertainties=Counter(row["control"]["uncertainty_reason"] for row in self.frames
                                                  if row["control"]["uncertainty_reason"]),
                    unavailable_ego_samples=sum(row["ego"] is None for row in self.frames),
                    before_s=self.config.before_s, after_s=self.config.after_s)
        (folder / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        self.frames.clear()


def window(frames, indices, event, dt, duration):
    """Collect contiguous samples outward from the physical boundary."""
    wanted = ceil(duration / dt - 1e-9)
    speeds = []
    reason = None
    for index in indices:
        frame = frames[index]
        if frame["ego"] is None:
            reason = frame["sample_status"]
        elif frame["control"]["physical_phase"] == "unknown":
            reason = frame["control"]["uncertainty_reason"]
        elif any(other != event["event_id"] for other in frame["event_ids"]):
            reason = "other_physical_event"
        if reason:
            break
        speeds.append(frame["ego"]["speed_mps"])
        if len(speeds) == wanted:
            break
    return dict(mean_speed_mps=mean(speeds) if speeds else None, samples=len(speeds),
                sampled_s=len(speeds) * dt, requested_s=duration, complete=len(speeds) == wanted,
                truncated_by=None if len(speeds) == wanted else (reason or "episode_boundary"))


def safety(frames, role_lanes):
    gaps, ttcs, dracs = [], [], []
    deceleration = Counter()
    availability = Counter()
    for frame in frames:
        ego = frame["ego"]
        if ego:
            deceleration["ego"] = max(deceleration["ego"], -ego["acceleration_mps2"])
        for role, lane in role_lanes.items():
            state = lane_state(frame, lane["road"], lane["lane"])
            for side in ("front", "rear"):
                key = f"{role}_{side}"
                neighbors = state[side] if state else None
                if neighbors is None:
                    availability[f"{key}:unavailable"] += 1
                elif not neighbors:
                    availability[f"{key}:no_vehicle"] += 1
                for neighbor in neighbors or ():
                    availability[f"{key}:{neighbor['ttc_status']}"] += 1
                    if neighbor["net_gap_m"] is not None:
                        gaps.append(neighbor["net_gap_m"])
                    if neighbor["ttc_s"] is not None:
                        ttcs.append(neighbor["ttc_s"])
                    if neighbor["drac_mps2"] is not None:
                        dracs.append(neighbor["drac_mps2"])
                    other = frame["vehicles"].get(neighbor["vehicle_id"])
                    if other:
                        deceleration[key] = max(deceleration[key], -other["acceleration_mps2"])
    return dict(min_gap=min(gaps, default=None), min_ttc=min(ttcs, default=None),
                max_drac_mps2=max(dracs, default=None), max_deceleration_mps2=dict(deceleration),
                observations=dict(availability))


def event_statistics(frames, event, config, dt):
    first, last = event["first_frame"], event["last_frame"]
    before = window(frames, range(first - 1, -1, -1), event, dt, config.before_s)
    after = window(frames, range(last + 1, len(frames)), event, dt, config.after_s)
    if event["event_status"] == "unfinished":
        after = window(frames, (), event, dt, config.after_s)
    segment = frames[first:last + 1]
    measured = [frame["ego"] for frame in segment if frame["ego"] is not None]
    start, end = frames[first]["ego"], frames[last]["ego"]
    pre_motion = frames[first - 1]["ego"]
    roles = dict(source=event["source_lane"], target=event["target_lane"])
    speed_before, speed_after = before["mean_speed_mps"], after["mean_speed_mps"]
    intact = len(measured) == len(segment) and not any(EGO in row["teleports"] for row in segment)
    start_demand = pre_motion["min_lane_changes_required"] if pre_motion else None
    end_demand = end["min_lane_changes_required"] if end else None
    demand_comparable = (event["event_status"] == "completed" and pre_motion and end
                         and pre_motion["road"] == end["road"] == roles["source"]["road"]
                         and pre_motion["lane"] == roles["source"]["lane"]
                         and end["lane"] == roles["target"]["lane"]
                         and start_demand is not None and end_demand is not None)
    unknown = event["unknown_reason"]
    if unknown is None and not intact:
        unknown = "missing_or_teleported_ego_sample"
    during_safety = safety(segment, roles)
    flags = {name: [row["time"] for row in segment if EGO in row[name]]
             for name in ("collisions", "emergency_stops", "teleports")}
    return dict(speed_before=speed_before, speed_after=speed_after,
                speed_during=mean(row["speed_mps"] for row in measured) if measured else None,
                during_samples=len(measured), during_sampled_s=len(measured) * dt,
                observed_duration_s=event["end_time"] - event["start_time"],
                observed_distance_m=end["odometer_m"] - start["odometer_m"] if intact else None,
                speed_delta_mps=speed_after - speed_before if speed_after is not None and speed_before is not None else None,
                windows=dict(before=before, after=after),
                min_gap=during_safety["min_gap"], min_ttc=during_safety["min_ttc"],
                safety=dict(pre_motion=safety(frames[first - 1:first], roles),
                            during=during_safety, ego_event_times=flags),
                route_change=dict(before=start_demand, after=end_demand,
                                  same_edge_completed_delta=end_demand - start_demand if demand_comparable else None),
                evaluation_valid=intact and before["complete"] and after["complete"]
                and not unknown and event["event_status"] == "completed",
                unknown_reason=unknown)
