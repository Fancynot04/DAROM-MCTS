"""Frozen J2 single-Ego entry point for the shared A/B execution protocol."""

from dataclasses import asdict
import json
from math import isclose
from pathlib import Path
import re
import subprocess
from tempfile import mkdtemp
from xml.etree import ElementTree as ET

import numpy as np
import traci

from src.experiment_tracking import sha256
from .control import LaneChangeRequest
from .j2_driving_evaluation import DrivingRecorder
from .j2_observation import (
    ACTOR_DIM, CRITIC_DIM, J2_ASYNC_OBS_V1, J2ObservationSnapshot,
    observation_schema, remaining_d3_entry_distance,
)
from .episode import DrivingEpisode
from .sumo_world import SUMO_DIR, SumoWorld


FROZEN = SUMO_DIR / "j2_statistical_v1"
FROZEN_NET = SUMO_DIR / "j107_j2" / "Antwerp.j107-j2.net.xml"
DETECTORS = FROZEN / "easy" / "detectors.add.xml"
EGO_ROUTE = ("O3", "E75", "E76", "E77", "D3")
VERSION = "1.18.0"
WARMUP = {"easy": 100, "medium": 100, "hard": 200}


def _option(root, key):
    node = root.find(key)
    if node is None or not node.get("value"):
        raise ValueError(f"Missing J2 setting {key}")
    return node.get("value")


class J2CommonWorld(SumoWorld):
    """Use the explicit SUMO executable and a frozen J2 route input."""

    def __init__(self, config, binary, work_dir, route_sha256):
        config, self.binary = Path(config).resolve(), Path(binary).resolve()
        root = ET.parse(config).getroot()
        net = (config.parent / _option(root, "input/net-file")).resolve()
        route = (config.parent / _option(root, "input/route-files")).resolve()
        seed = int(_option(root, "random_number/seed"))
        super().__init__(seed=seed, route_file=route)
        self.config_seed = seed
        self.snapshot_diagnostics = False
        self.reload_on_reset = False
        self.skip_schema_validation = False
        self.use_libsumo = False

        hashes = dict(line.split(maxsplit=1)[::-1] for line in (FROZEN / "SHA256SUMS").read_text().splitlines()
                      if line.strip())
        def frozen_hash(path):
            return hashes[str(path.relative_to(SUMO_DIR.parent))]

        if sha256(net) != frozen_hash(FROZEN_NET) or sha256(DETECTORS) != frozen_hash(DETECTORS):
            raise ValueError("Unexpected J2 network or detector content")
        expected = ET.parse(FROZEN / "easy" / "Antwerp_J2_easy-s44.sumocfg").getroot()
        if [node.tag for node in root] != [node.tag for node in expected]:
            raise ValueError("Unexpected J2 configuration sections")
        for section in ("input", "random_number"):
            if sorted(x.tag for x in root.findall(f"{section}/*")) != sorted(
                x.tag for x in expected.findall(f"{section}/*")
            ):
                raise ValueError(f"Unexpected J2 {section} keys")
        for section in ("time", "processing"):
            if {x.tag: x.get("value") for x in root.findall(f"{section}/*")} != {
                x.tag: x.get("value") for x in expected.findall(f"{section}/*")
            }:
                raise ValueError(f"Unexpected J2 {section} options")

        stock_tier = next((tier for tier in WARMUP if config ==
                           FROZEN / tier / f"Antwerp_J2_{tier}-s44.sumocfg"), None)
        if stock_tier is not None:
            stock_route = FROZEN / stock_tier / f"Antwerp_J2_{stock_tier}-s44.rou.xml"
            if sha256(config) != frozen_hash(config) or sha256(route) != frozen_hash(stock_route):
                raise ValueError("Unexpected frozen seed 44 inputs")
        elif not route_sha256 or sha256(route) != route_sha256:
            raise ValueError("Archived J2 configurations require the expected route SHA-256")

        self.net_file = net
        self.config = config
        self.input_route = route
        self.stock_tier = stock_tier
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        routes = ET.parse(route)
        ego_entries = [x for x in routes.getroot() if x.get("id") == "ego" and x.tag != "vType"]
        if any(x.tag in ("trip", "vehicle", "flow") and
               (x.get("id") in ("ego_1", "ego_2") or
                (x.get("type") == "ego" and x.get("id") != "ego")) for x in routes.getroot()):
            raise ValueError("J2 accepts only one controlled Ego")
        if stock_tier is None and (len(ego_entries) != 1 or ego_entries[0].tag != "trip"
                                   or ego_entries[0].get("from") != "O3"
                                   or ego_entries[0].get("to") != "D3"):
            raise ValueError("Expected one archived O3→D3 Ego trip")
        if stock_tier is not None:
            depart = WARMUP[stock_tier]
            route_root = routes.getroot()
            route_root.insert(0, ET.Element("vType", id="ego", vClass="passenger", length="4.2",
                                            width="1.8", maxSpeed="33.3333333333", accel="5.0",
                                            decel="5.0", sigma="0", speedFactor="1.0",
                                            color="yellow", guiShape="passenger/sedan"))
            insertion = next(i for i, node in enumerate(route_root)
                             if node.tag == "trip" and float(node.get("depart")) > depart)
            route_root.insert(insertion, ET.Element("trip", id="ego", type="ego", depart=f"{depart}.0",
                                                   departLane="0", departSpeed="10", speedFactor="1.0",
                                                   color="red", **{"from": "O3", "to": "D3"}))
            folder = Path(mkdtemp(prefix="inputs-", dir=self.work_dir))
            self.route_file = folder / "ego.rou.xml"
            routes.write(self.route_file, encoding="utf-8", xml_declaration=True)
        self.runtime = {
            "binary": str(self.binary), "binary_sha256": sha256(self.binary),
            "config": str(config), "config_sha256": sha256(config),
            "net": str(net), "net_sha256": sha256(net),
            "input_route": str(route), "input_route_sha256": sha256(route),
            "route": str(self.route_file), "route_sha256": sha256(self.route_file), "seed": seed,
        }

    def start(self):
        if self.conn is not None:
            if not self.reload_on_reset:
                raise RuntimeError("J2 SUMO process is already running")
            command = self.runtime["command"]
            self.conn.load(command[1:])
            return self._validate_start(command)

        version = subprocess.check_output([str(self.binary), "--version"], text=True, timeout=10)
        banner = version.splitlines()[0]
        if not re.search(r"\bVersion 1\.18\.0(?:\s|$)", banner):
            raise ValueError(f"Expected SUMO {VERSION}, got {banner}")
        folder = Path(mkdtemp(prefix="rollout-", dir=self.work_dir))
        detector = ET.parse(DETECTORS)
        for loop in detector.getroot():
            loop.set("file", str(folder / f"{loop.get('id')}.xml"))
        additional = folder / "detectors.add.xml"
        detector.write(additional)
        self.label = folder.name
        command = [str(self.binary), "-c", str(self.config), "--net-file", str(self.net_file),
                   "--route-files", str(self.route_file), "--additional-files", str(additional),
                   "--seed", str(self.seed), "--no-step-log", "true"]
        if self.skip_schema_validation:
            command.extend(("--xml-validation", "never", "--xml-validation.net", "never",
                            "--xml-validation.routes", "never"))
        if self.snapshot_diagnostics:
            command.extend(("--save-state.rng", "true", "--save-state.precision", "17",
                            "--error-log", str(folder / "sumo-errors.log")))
        if self.lanechange_output is not None:
            command.extend(["--lanechange-output", str(self.lanechange_output),
                            "--lanechange-output.started", "true", "--lanechange-output.ended", "true"])
        if self.use_libsumo:
            from src.j2_mcts_fork import load_libsumo, require_single_thread

            require_single_thread()
            libsumo = load_libsumo()
            if libsumo.isLoaded():
                raise RuntimeError("A Libsumo instance is already active in this process")
            libsumo.start(command)
            self.conn = libsumo
            self.runtime.update(binding="libsumo", libsumo_sha256=sha256(Path(libsumo._libsumo.__file__)))
        else:
            traci.start(command, label=self.label)
            self.conn = traci.getConnection(self.label)
        return self._validate_start(command)

    def _validate_start(self, command):
        try:
            simulation = self.conn.simulation
            live_version = self.conn.getVersion()[1]
            dt = simulation.getDeltaT()
            resolution = float(simulation.getOption("lateral-resolution"))
            if (live_version != f"SUMO {VERSION}" or not isclose(dt, .1) or not isclose(resolution, .8)
                    or int(simulation.getOption("seed")) != self.seed
                    or Path(simulation.getOption("net-file")).resolve() != self.net_file
                    or Path(simulation.getOption("route-files")).resolve() != self.route_file
                    or len(self.conn.inductionloop.getIDList()) != 44):
                raise RuntimeError("Active SUMO session does not match the frozen J2 runtime")
        except Exception:
            self.close()
            raise
        self.runtime.update(version=live_version, step_s=dt, lateral_resolution=resolution,
                            seed=self.seed, command=command)
        return self.conn


class J2CommonEnv(DrivingEpisode):
    """Shared A/B execution protocol, available independently of any Actor."""

    def __init__(self, config, binary, work_dir, *, route_sha256=None,
                 observation_version=J2_ASYNC_OBS_V1, reward_config=None, driving_evaluation=None,
                 allow_sumo_seed_override=False, lateral_recovery=False):
        if observation_version not in (J2_ASYNC_OBS_V1, "legacy"):
            raise ValueError(f"Unsupported J2 observation version: {observation_version}")
        self.j2_world = J2CommonWorld(config, binary, work_dir, route_sha256)
        self.allow_sumo_seed_override = allow_sumo_seed_override
        super().__init__(route_file=self.j2_world.route_file, collect_control_trace=True,
                         lateral_decision_interval_steps=5, decision_intent_history=True,
                         lane_change_request=LaneChangeRequest("uniform", 4.0), reward_config=reward_config,
                         lateral_recovery=lateral_recovery)
        self.observation_version = observation_version
        self.driving_evaluation = driving_evaluation
        self._observation_snapshot = None
        if observation_version == J2_ASYNC_OBS_V1:
            self.target_exit_dim = 0

    def observation_snapshot(self):
        """Return the versioned Actor/Critic pair for the next active action."""
        return self._observation_snapshot

    def _update_policy_observations(self, observations, infos):
        if self.observation_version == "legacy":
            return super()._update_policy_observations(observations, infos)

        ego_id = "ego"
        info = infos[ego_id]
        self._observation_snapshot = None
        info["observation_version"] = self.observation_version
        if info["status"] != "active":
            self.policy_observations.setdefault(ego_id, np.zeros(ACTOR_DIM, dtype=np.float32))
            info.update(observation_ready=False, observation_age=None, sampled_delay=None, received_packet=False)
            return

        state = self.control_state(ego_id)
        traffic = observations[ego_id]
        ego = traffic[0].copy()
        distance = remaining_d3_entry_distance(self.world.conn.vehicle, ego_id, state.road)
        ego[0] = distance

        if ego_id not in self.delay_buffer.active:
            delayed = self.delay_buffer.activate(ego_id, traffic)
        else:
            delayed = self.delay_buffer.update(ego_id, traffic)
        policy = self.action_history.encode(ego_id, delayed.observation, delay=delayed.age)
        snapshot = J2ObservationSnapshot.capture(state, info["simulation_time"], delayed.age, policy, traffic, ego)
        self._observation_snapshot = snapshot
        self.policy_observations[ego_id] = snapshot.actor
        info.update(observation_ready=True, observation_age=delayed.age, sampled_delay=delayed.sampled_delay,
                    received_packet=delayed.received_packet, remaining_d3_entry_distance_m=distance)

    def make_world(self, seed):
        return self.j2_world

    def _prepare_reset(self):
        if self.j2_world.reload_on_reset and self.j2_world.conn is not None:
            if self._driving_recorder is not None:
                raise RuntimeError("In-process reload requires a dedicated search worker")
            self._observation_snapshot = None
        else:
            super()._prepare_reset()

    def reset(self, seed=None):
        config_seed = self.j2_world.config_seed
        if seed is not None and seed != config_seed and not self.allow_sumo_seed_override:
            raise ValueError("Use the seed declared in the J2 configuration")
        self.j2_world.seed = config_seed if seed is None else seed
        try:
            # The explicit override is for SUMO. Keep observation delay tied to the input config.
            result = super().reset(seed=config_seed)
            vehicle = self.world.conn.vehicle
            effective = (tuple(vehicle.getRoute("ego")), vehicle.getSpeedMode("ego"),
                         vehicle.getLaneChangeMode("ego"), vehicle.getMaxSpeedLat("ego"))
            if effective[:3] != (EGO_ROUTE, 32, 0) or not isclose(effective[3], 1.0):
                raise RuntimeError(f"Unexpected active J2 Ego configuration: {effective}")
            self.j2_world.runtime.update(
                ego_route=effective[0], speed_mode=effective[1], lane_change_mode=effective[2],
                max_speed_lat=effective[3], lateral_interval_steps=self.lateral_decision_interval_steps,
                lane_change_request=self.lane_change_request.settings(),
                lateral_recovery=self.lateral_recovery,
                observation_version=self.observation_version,
            )
            if self.observation_version == J2_ASYNC_OBS_V1:
                self.j2_world.runtime.update(observation_schema=observation_schema(),
                                             actor_observation_dim=ACTOR_DIM, critic_observation_dim=CRITIC_DIM)
            if self.driving_evaluation is not None:
                self._driving_recorder = DrivingRecorder(self.driving_evaluation, self)
            return result
        except Exception:
            self.close()
            raise

    def step(self, actions):
        result = super().step(actions)
        if self._driving_recorder is not None:
            _, _, terminated, truncated, info = result
            self._driving_recorder.record(self, info["ego"], terminated["ego"] or truncated["ego"])
        return result

    def close(self):
        recorder, self._driving_recorder = self._driving_recorder, None
        try:
            if recorder is not None:
                recorder.finish("external_cutoff")
        finally:
            self._observation_snapshot = None
            super().close()


def add_j2_rollout_arguments(parser):
    for name, help_text in (
        ("config", "Frozen J2 seed-44 or archived episode SUMO configuration"),
        ("sumo-binary", "Explicit SUMO 1.18.0 executable"),
        ("work-dir", "Directory for separated J2 rollout and detector outputs"),
        ("route-sha256", "Required expected route hash for archived episode inputs"),
    ):
        parser.add_argument(f"--j2-{name}", type=Path if name != "route-sha256" else str, help=help_text)
    parser.add_argument("--j2-rollout-steps", type=int, help="Short scripted rollout without an optimizer")


def run_j2_rollout(args):
    """Run the scripted rollout using the common J2 protocol."""
    config, binary, work_dir, steps, digest = (
        getattr(args, name, None) for name in
        ("j2_config", "j2_sumo_binary", "j2_work_dir", "j2_rollout_steps", "j2_route_sha256")
    )
    if all(value is None for value in (config, binary, work_dir, steps, digest)):
        return False
    if (not all((config, binary, work_dir)) or steps is None or not 1 <= steps <= 2500
            or getattr(args, "decision_interval_steps", None) not in (None, 1)):
        raise ValueError("J2 rollout requires config, SUMO executable, work directory, 1–2500 steps and per-step longitudinal decisions")
    if (getattr(args, "lane_change_request_mode", None) not in (None, "uniform")
            or getattr(args, "lane_change_request_duration", None) not in (None, 4.0)
            or getattr(args, "lane_change_gate", "off") != "off"
            or getattr(args, "checkpoint", None) is not None or getattr(args, "scenario", None) is not None
            or getattr(args, "gui", False)):
        raise ValueError("J2 scripted rollout uses the fixed common protocol and accepts no legacy scenario or checkpoint")
    env = J2CommonEnv(config, binary, work_dir, route_sha256=digest)
    opportunities = 0
    try:
        env.reset()
        for _ in range(steps):
            state = env.control_state("ego")
            _, _, done, _, info = env.step({"ego": (0.0, 0.0)})
            intent = info["ego"]["lateral_control_intent"]
            if intent is not None:
                opportunities += int(state.lateral_decision_due)
            if done["ego"]:
                break
        print(json.dumps({"runtime": env.j2_world.runtime, "active_steps": env.active_steps["ego"],
                          "lateral_opportunities": opportunities,
                          "state": asdict(env.control_state("ego"))}, ensure_ascii=False))
    finally:
        env.close()
    return True


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run a scripted J2 single-Ego rollout.")
    add_j2_rollout_arguments(parser)
    if not run_j2_rollout(parser.parse_args()):
        parser.error("provide the J2 configuration, binary, work directory and rollout length")
