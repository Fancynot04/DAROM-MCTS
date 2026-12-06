"""Metrics for a single-decision LC/KEEP comparison on the J2 route."""

from math import fsum, isclose, isfinite

from src.envs.j2_driving_evaluation import safety


class RouteStation:
    """A common longitudinal axis using identically stationed route lanes."""

    def __init__(self, network, plan):
        self.lanes = {}
        lengths = {row["id"]: float(row["length"])
                   for lanes in network.lanes.values() for row in lanes.values()}
        offset = 0.0
        for index, road in enumerate(plan.route):
            lanes = [row["id"] for row in network.lanes[road].values()]
            length = lengths[lanes[0]]
            if not all(isclose(lengths[lane], length, abs_tol=.001, rel_tol=0) for lane in lanes):
                break
            self.lanes.update({(index, lane): (offset, length) for lane in lanes})
            offset += length
            if index == len(plan.route) - 1:
                break
            chains = {chain for (source_index, _), links in plan.passage_links.items()
                      if source_index == index for chain in links.values()}
            if not chains:
                break
            spans = [fsum(lengths[lane] for lane in chain) for chain in sorted(chains)]
            if not all(isclose(span, spans[0], abs_tol=.001, rel_tol=0) for span in spans):
                break
            for chain in chains:
                cursor = offset
                for lane in chain:
                    station = cursor, lengths[lane]
                    if self.lanes.setdefault((index, lane), station) != station:
                        raise ValueError(f"Conflicting route station for {lane}")
                    cursor += lengths[lane]
            offset += spans[0]

    def position(self, ego):
        if ego is None:
            return None
        lane = self.lanes.get((ego["route_index"], ego["lane_id"]))
        position = ego["lane_position_m"]
        if lane and isfinite(position) and -.001 <= position <= lane[1] + .001:
            return lane[0] + position
        return None


def prefix_distance(steps, dt):
    """Sum sampled left endpoints for intervals actually executed by the Ego."""
    return fsum(step["speed_mps"] for step in steps) * dt


def delta(trace, key, end):
    start, finish = trace[0].get(key), trace[end].get(key)
    if start is None or finish is None:
        return None
    return finish - start


def branch_metrics(branch, intervals, dt, roles):
    trace = branch["trace"]
    end = min(intervals, branch["advanced"])
    segment = trace[:end + 1]
    begin_time = trace[0]["time"]
    terminal = branch["terminal"]
    if terminal and terminal["effective_time"] > begin_time + intervals * dt + 1e-7:
        terminal = None
    risks = safety(segment, roles)
    current = [neighbor for row in segment for side in ("front", "rear")
               for neighbor in row["lanes"].get("current", {}).get(side) or ()]
    risks.update(current_lane_min_gap_m=min((row["net_gap_m"] for row in current
                                               if row["net_gap_m"] is not None), default=None),
                 current_lane_min_ttc_s=min((row["ttc_s"] for row in current
                                             if row["ttc_s"] is not None), default=None),
                 current_lane_measurements=len(current))
    flags = {name: [row["time"] for row in segment if "ego" in row[name]]
             for name in ("collisions", "emergency_stops", "teleports")}
    distance = prefix_distance([row["ego"] for row in segment[:-1]], dt)
    station = None if flags["teleports"] else delta(trace, "route_station_m", end)
    return dict(executed_intervals=end, valid_time_s=end * dt, integrated_distance_m=distance,
                average_speed_mps=distance / (end * dt) if end else None,
                actual_odometer_delta_m=delta(trace, "odometer_m", end),
                route_progress_m=station,
                route_progress_unknown_reason=(None if station is not None else
                                               "ego_teleported" if flags["teleports"] else "station_endpoint_unavailable"),
                time_loss_s=delta(trace, "time_loss_s", end),
                stopped_time_s=sum(row["ego"]["speed_mps"] <= .1 for row in segment[:-1]) * dt,
                safety=risks, event_times=flags, terminal=terminal,
                remaining_lane_changes=segment[-1]["ego"]["min_lane_changes_required"]
                if segment[-1]["ego"] else None,
                entered_d3=any(row["ego"] and row["ego"]["on_d3"] for row in segment)
                or (terminal and terminal["reason"] == "Arrived") or False)


def compare_window(lc, keep, horizon, dt, roles, prestate_match):
    intervals = round(horizon / dt)
    a, b = (branch_metrics(branch, intervals, dt, roles) for branch in (lc, keep))
    common = min(a["executed_intervals"], b["executed_intervals"])
    valid = prestate_match and common == intervals
    reason = None
    if not prestate_match:
        reason = "prestate_or_replay_mismatch"
    elif not valid:
        reason = {name: (branch["terminal"] or {}).get("reason") or "insufficient_intervals"
                  for name, branch in (("lc", a), ("keep", b)) if branch["executed_intervals"] < intervals}
    common_gain = None
    if prestate_match and common:
        common_gain = fsum(l["ego"]["speed_mps"] - k["ego"]["speed_mps"]
                           for l, k in zip(lc["trace"][:common], keep["trace"][:common])) * dt
    route_gain = None
    if valid and a["route_progress_m"] is not None and b["route_progress_m"] is not None:
        route_gain = a["route_progress_m"] - b["route_progress_m"]
    return dict(horizon=horizon, evaluation_valid=valid, invalid_reason=reason,
                lc_distance=a["integrated_distance_m"] if valid else None,
                keep_distance=b["integrated_distance_m"] if valid else None,
                counterfactual_gain=common_gain if valid else None,
                mean_speed_gain=common_gain / horizon if valid else None,
                route_progress_gain=route_gain, common_time_s=common * dt, common_gain_m=common_gain,
                lc_outcome=a, keep_outcome=b)
