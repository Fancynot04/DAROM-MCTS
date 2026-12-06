"""Read-only TraCI samples for the J2 driving evaluation."""

from math import isfinite

from traci.exceptions import TraCIException

from .j2_observation import remaining_d3_entry_distance
from .lane_change import laterally_settled


EGO = "ego"


def _vehicle(vehicle, vehicle_id):
    return dict(id=vehicle_id, road=vehicle.getRoadID(vehicle_id), lane_id=vehicle.getLaneID(vehicle_id),
                lane=vehicle.getLaneIndex(vehicle_id), lane_position_m=vehicle.getLanePosition(vehicle_id),
                route_index=vehicle.getRouteIndex(vehicle_id), speed_mps=vehicle.getSpeed(vehicle_id),
                acceleration_mps2=vehicle.getAcceleration(vehicle_id), length_m=vehicle.getLength(vehicle_id))


def conflict(net_gap, closing):
    """Constant-speed TTC and constant-deceleration DRAC, in SI units."""
    if not all(value is not None and isfinite(value) for value in (net_gap, closing)):
        return dict(ttc_status="unavailable", ttc_s=None, drac_mps2=None)
    if closing <= 0:
        return dict(ttc_status="not_closing", ttc_s=None, drac_mps2=0.0 if net_gap > 0 else None)
    return dict(ttc_status="valid", ttc_s=max(net_gap, 0.0) / closing,
                drac_mps2=closing ** 2 / (2 * net_gap) if net_gap > 0 else None)


def sample(env, watch=(), *, collisions=(), arrivals=(), emergency_stops=()):
    conn = env.world.conn
    vehicle, sim = conn.vehicle, conn.simulation
    present = set(vehicle.getIDList())
    teleports = set(sim.getStartingTeleportIDList()) | set(sim.getEndingTeleportIDList())
    frame = dict(time=sim.getTime(), active_step=env.active_steps[EGO], ego=None, lanes={},
                 vehicles={}, watched_ids=sorted(watch), collisions=sorted(collisions),
                 arrivals=sorted(arrivals), emergency_stops=sorted(emergency_stops),
                 teleports=sorted(teleports), sample_status="ego_unavailable")

    def read(other):
        states = frame["vehicles"]
        if other not in states:
            states[other] = _vehicle(vehicle, other) if other in present and other not in teleports else None
        return states[other]

    for other in watch:
        read(other)
    if EGO not in present or EGO in teleports:
        return frame

    ego = _vehicle(vehicle, EGO)
    network = env.lane_network
    plan = env.route_lane_plans[EGO]
    road, lane = ego["road"], ego["lane"]
    lane_id = ego["lane_id"]
    ego.update(xy_m=vehicle.getPosition(EGO), odometer_m=vehicle.getDistance(EGO),
               lateral_position_m=vehicle.getLateralLanePosition(EGO),
               lateral_speed_mps=vehicle.getLateralSpeed(EGO),
               lane_remaining_m=conn.lane.getLength(lane_id) - ego["lane_position_m"])
    width, ego_width = conn.lane.getWidth(lane_id), vehicle.getWidth(EGO)
    ego["merge_lateral_clearance"] = abs(ego["lateral_position_m"]) <= (width - ego_width) / 2 + 1e-3
    ego["settled"] = laterally_settled(ego["lateral_position_m"], ego["lateral_speed_mps"],
                                      width, ego_width)
    try:
        ego["distance_d3_entry_m"] = remaining_d3_entry_distance(vehicle, EGO, road)
    except (RuntimeError, TraCIException):
        ego["distance_d3_entry_m"] = None
    position = env._route_lane_position(EGO)
    signed = plan.signed_changes.get(position)
    ego.update(stage=None, route_node=position, min_lane_changes_signed=signed,
               min_lane_changes_required=None if signed is None else abs(signed),
               forward_route_lane=None if position is None else position in plan.forward_lanes,
               on_d3=road == "D3", mapped_connection=plan.internal_connections.get((ego["route_index"], lane_id)))
    frame.update(ego=ego, sample_status="available")

    def measurements(entries, rear):
        result = []
        for other, gap in entries:
            if not other:
                continue
            neighbor = read(other)
            if neighbor is None or not isfinite(gap):
                result.append(dict(vehicle_id=other, net_gap_m=None, relative_speed_mps=None,
                                   **conflict(None, None)))
                continue
            net_gap = gap + vehicle.getMinGap(other if rear else EGO)
            relative = neighbor["speed_mps"] - ego["speed_mps"]
            result.append(dict(vehicle_id=other, net_gap_m=net_gap, relative_speed_mps=relative,
                               **conflict(net_gap, relative if rear else -relative)))
        return result

    for offset, side in ((0, "current"), (1, "left"), (-1, "right")):
        index = lane + offset
        attributes = network.lanes.get(road, {}).get(index)
        lane_info = dict(index=index, exists=attributes is not None, lane_id=None, mapping_status="absent",
                         forward_links=[], legal_lateral_neighbor=None, front=None, rear=None)
        frame["lanes"][side] = lane_info
        if attributes is None:
            continue
        key = ego["route_index"], attributes["id"]
        links = plan.passage_links.get(key)
        lane_info.update(lane_id=attributes["id"], mapping_status="mapped" if links is not None else "unknown",
                         forward_links=[dict(target=target, via=via, internal_lanes=chain)
                                        for (target, via), chain in (links or {}).items()],
                         legal_lateral_neighbor=(position[0], index) in plan.lateral_neighbors.get(position, ())
                         if position is not None and not road.startswith(":") and offset else None)
        if not offset:
            leader, follower = vehicle.getLeader(EGO, 100.0), vehicle.getFollower(EGO, 100.0)
            front, rear = (leader,) if leader else (), (follower,) if follower else ()
        elif road.startswith(":"):
            continue
        elif offset > 0:
            front, rear = vehicle.getLeftLeaders(EGO), vehicle.getLeftFollowers(EGO)
        else:
            front, rear = vehicle.getRightLeaders(EGO), vehicle.getRightFollowers(EGO)
        lane_info.update(front=measurements(front, False), rear=measurements(rear, True))
    return frame
