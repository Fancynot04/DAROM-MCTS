"""Observed driving behavior on the First route, independently of LC/KEEP benefits."""

from collections import Counter

ROAD_STAGES = dict(O3="Approach", E75="Merge", E76="Weaving", E77="Exit", D3="Destination")
BEHAVIORS = ("ActiveMerge", "NaturalMerge", "TowardExit", "AwayFromExit", "RouteNeutral",
             "OvertakeCandidate", "OvertakeCompleted", "ReverseLC", "TopologyTransition")


def location(ego, distance=None):
    ego = ego or {}
    distance = ego.get("distance_to_exit_split", distance)
    phase = None
    if distance is not None:
        phase = "Efficiency" if distance >= 960 else "RoutePriority" if distance <= 480 else "Transition"
    road = ego.get("road")
    return dict(road=road, stage=ROAD_STAGES.get(road), reward_stage=phase,
                distance_to_exit_split=distance, min_lane_changes_required=ego.get("min_lane_changes_required"))


def topology_transitions(trace):
    """One passage per verified external-lane connection, including its observed via chain."""
    previous = None
    via = []
    result = []
    for frame in trace:
        ego = frame["ego"]
        if not ego or "ego" in frame["teleports"]:
            previous, via = None, []
            continue
        if ego["road"].startswith(":"):
            if not via or via[-1] != ego["lane_id"]:
                via.append(ego["lane_id"])
            continue
        if previous and previous["ego"]["road"] != ego["road"]:
            source = previous["ego"]
            for link in previous["lanes"]["current"]["forward_links"]:
                if link["target"] != ego["lane_id"] or via and list(link["internal_lanes"]) != via:
                    continue
                labels = ["TopologyTransition"]
                if (source["lane_id"] == "E75_0" and ego["lane_id"] == "E76_0"
                        and link["via"].startswith(":J104_")):
                    labels.append("NaturalMerge")
                result.append(dict(time=frame["time"], source=source["lane_id"], target=ego["lane_id"],
                                   via=link["via"], behavior=labels))
                break
        previous, via = frame, []
    return result


def describe_events(events, trace, requests, maneuvers, locations):
    by_time = {frame["time"]: index for index, frame in enumerate(trace)}
    previous = None
    for event in events:
        idx = by_time[event["decision_time"]]
        start, end = event["first_frame"], event["last_frame"]
        completed = event["event_status"] == "completed" and not event["unknown_reason"]
        before = trace[start - 1]["ego"]
        after = trace[end]["ego"]
        direction = event["target_lane"]["lane"] - event["source_lane"]["lane"]
        labels = []
        if completed:
            delta = event["route_change"]["same_edge_completed_delta"]
            if delta is not None:
                labels.append("TowardExit" if delta < 0 else "AwayFromExit" if delta > 0 else "RouteNeutral")
            if (delta is not None and before["road"] == "E75" and before["lane"] == 0 and after["lane"] > 0
                    and after["merge_lateral_clearance"] and after["merge_completed"]):
                labels.append("ActiveMerge")
        if (previous and previous["source_lane"]["road"] == event["source_lane"]["road"]
                and previous["target_lane"]["lane"] - previous["source_lane"]["lane"] == -direction):
            labels.append("ReverseLC")
        previous = event
        maneuver = maneuvers.get(event.get("maneuver_id"))
        if maneuver:
            first = requests[maneuver["request_ids"][0]]
            decision = trace[first["decision_frame"]]
            leader = maneuver["original_leader_id"]
            if (first["request_id"] in event["request_ids"] and any(
                    row["vehicle_id"] == leader and row["net_gap_m"] is not None and row["net_gap_m"] >= 0
                    and row["relative_speed_mps"] is not None and row["relative_speed_mps"] < 0
                    for row in decision["lanes"]["current"]["front"] or ())):
                labels.append("OvertakeCandidate")
            # Credit the outbound event that had actually completed at the first clearance.
            if maneuver.get("passed") and completed and event["end_time"] <= maneuver["passed_time"]:
                members = [e for e in events if e["event_id"] in maneuver["event_ids"]
                           and e["event_status"] == "completed" and not e["unknown_reason"]
                           and e["end_time"] <= maneuver["passed_time"]]
                if members and event is members[-1]:
                    labels.append("OvertakeCompleted")
        yield dict(behavior=labels, decision=locations[idx], onset=locations[start],
                   completion=locations[end] if completed else None)


def behavior_counts(events, transitions):
    counts = Counter(label for row in [*events, *transitions] for label in row["behavior"])
    return {name: counts[name] for name in BEHAVIORS}
