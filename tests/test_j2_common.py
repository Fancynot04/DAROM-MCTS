"""Validate the opt-in J2 setup without starting a simulator."""

import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from src.envs.control import LaneChangeRequest
from src.envs.j2_common import FROZEN, J2CommonEnv


def test_public_entry_keeps_frozen_background_and_adds_only_the_ego(tmp_path):
    folder = FROZEN / "easy"
    env = J2CommonEnv(folder / "Antwerp_J2_easy-s44.sumocfg", sys.executable, tmp_path)
    background = ET.parse(folder / "Antwerp_J2_easy-s44.rou.xml").getroot()
    prepared = ET.parse(env.route_file).getroot()
    assert [ET.tostring(x) for x in prepared if x.get("id") != "ego"] == [
        ET.tostring(x) for x in background
    ]
    ego = prepared.find("./trip[@id='ego']")
    assert (ego.get("from"), ego.get("to"), ego.get("depart")) == ("O3", "D3", "100.0")
    assert len([x for x in prepared if x.tag == "trip" and x.get("id") == "ego"]) == 1
    assert env.lane_change_request == LaneChangeRequest("uniform", 4.0)
    assert env.lateral_decision_interval_steps == 5 and env.decision_intent_history
    assert not env.lane_change_gate_egos and not env.legacy_route_semantics
    assert env.control_state("ego") is None
    with pytest.raises(ValueError, match="seed declared"):
        env.reset(seed=45)


def test_archived_route_must_match_the_expected_hash(tmp_path):
    frozen = FROZEN / "easy" / "Antwerp_J2_easy-s44.sumocfg"
    config = ET.parse(frozen)
    for tag in ("net-file", "route-files"):
        entry = config.find(f"input/{tag}")
        entry.set("value", str((frozen.parent / entry.get("value")).resolve()))
    archived = tmp_path / "archived.sumocfg"
    config.write(archived)
    with pytest.raises(ValueError, match="route SHA-256"):
        J2CommonEnv(archived, Path(sys.executable), tmp_path, route_sha256="0" * 64)


def test_archived_route_with_second_ego_is_rejected(tmp_path):
    from src.experiment_tracking import sha256

    frozen = FROZEN / "easy" / "Antwerp_J2_easy-s44.sumocfg"
    config = ET.parse(frozen)
    net = config.find("input/net-file")
    net.set("value", str((frozen.parent / net.get("value")).resolve()))
    route = tmp_path / "episode.rou.xml"
    routes = ET.Element("routes")
    for ego_id in ("ego", "ego_2"):
        ET.SubElement(routes, "trip", {"id": ego_id, "from": "O3", "to": "D3", "depart": "100"})
    ET.ElementTree(routes).write(route)
    config.find("input/route-files").set("value", route.name)
    archived = tmp_path / "episode.sumocfg"
    config.write(archived)
    with pytest.raises(ValueError, match="only one controlled Ego"):
        J2CommonEnv(archived, sys.executable, tmp_path, route_sha256=sha256(route))
