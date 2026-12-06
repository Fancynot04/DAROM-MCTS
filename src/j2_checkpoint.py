"""Versioned J2 policy weights and atomic episode-boundary training snapshots."""

from copy import deepcopy
from dataclasses import asdict
from inspect import signature
from pathlib import Path
from time import perf_counter
import os
import random
from uuid import uuid4

import numpy as np
import torch

from src.agents.j2_policy import ACTION_SCALE, CRITIC_STATE_DIMS, POLICY_WIDTHS
from src.envs.j2_common import EGO_ROUTE, VERSION
from src.envs.j2_learning import REWARD_VERSION, TERMINATION_VERSION
from src.envs.j2_observation import observation_schema
from src.experiment_tracking import atomic_write, runtime_versions, sha256
from src.j2_critic_compat import CRITIC_MODE_ENTRY_HASHES
from src.j2_first_legal import ACTION_VERSION as LEGAL_ACTION_VERSION, PRE_LEGAL_HASHES, REVIEWED_ENTRY_HASHES
from src.j2_historical_reward import HISTORICAL_ENTRY_HASHES, HISTORICAL_REWARD_VERSION
from src.j2_implicit_reward import IMPLICIT_REWARD_VERSION
from src.j2_nonlinear_reward import NONLINEAR_COMPATIBLE_HASHES, NONLINEAR_REWARD_VERSION
from src.j2_r0 import LEGACY_ENTRY_PREDECESSORS, POST_R0_ENTRY_HASHES, R0_VERSION
from src.j2_speed_stalled import SPEED_STALLED_ENTRY_HASHES, SPEED_STALLED_VERSION


CHECKPOINT_VERSION = 2
NETWORK_VERSION = "j2_darom_twin_q_v1"
ACTION_VERSION = "j2_period_masked_joint_action_v1"
TRAFFIC_STRATEGY = "train_seed_plus_episode_index_v1"
ACTION_SEMANTICS = {"range": [-ACTION_SCALE, ACTION_SCALE], "lateral_period_steps": 5,
                    "replay": "longitudinal_and_period_masked_continuous_lateral_intent",
                    "log_density": "normalized_tanh_per_dimension"}

# The two shared modules only gained override hooks. These are the frozen pre-candidate hashes.
PRE_NONLINEAR_REWARD_HASHES = {
    "src/envs/route_preparation.py": "88321ac328e73d856604bed81e1ef480b28b57806eb2adf4bffe7aa0e1a3bc0a",
    "src/rewards/masac.py": "46cf181f450d126576fc7b4510ae3df7238df2376e8ff518689467edf93ca096",
}


PRE_CRITIC_MODE_HASHES = {
    **REVIEWED_ENTRY_HASHES,
    "src/agents/j2_policy.py": "57b0d2df965ebfaa9b1a7f697df86b4d0bed00d5b2cac58ea31e81706db24090",
}


def network_layout(variant, critic_mode="live"):
    width = POLICY_WIDTHS[variant]
    return {"encoder": {"traffic": [93, 64, 64], "gru": [20, 2, 64], "fusion": [134, 128, 256]},
            "policy_heads": [[256, width, width, 2]] if variant == "A" else [[256, width, width, 1]] * 2,
            "twin_q": [CRITIC_STATE_DIMS[critic_mode] + 2, 256, 256, 1]}


def model_contract(variant, legal=False, critic_mode="live"):
    return {"variant": variant, "network_version": NETWORK_VERSION, "networks": network_layout(variant, critic_mode),
            "critic_mode": critic_mode,
            "observation": observation_schema(), "action_version": LEGAL_ACTION_VERSION if legal else ACTION_VERSION, "action_semantics":
            {**ACTION_SEMANTICS, "lateral_mapping": LEGAL_ACTION_VERSION} if legal else ACTION_SEMANTICS}


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    tracked = ["src/j2_training.py", "src/j2_checkpoint.py", "src/experiment_tracking.py", "src/geometry.py"]
    tracked.extend(str(path.relative_to(root)) for path in (root / "src/agents").glob("j2_*.py"))
    for folder in ("envs", "rewards"):
        tracked.extend(str(path.relative_to(root)) for path in (root / "src" / folder).glob("*.py"))
    return {name: sha256(root / name) for name in sorted(tracked)}


def backend_contract(device):
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("J2 exact resume supports CPU and CUDA devices")
    return {"device": str(device), "libraries": runtime_versions(), "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(), "deterministic": torch.are_deterministic_algorithms_enabled(),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "cuda": str(torch.version.cuda) if device.type == "cuda" else None,
            "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if device.type == "cuda" else [],
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32}


def training_contract(trainer, env, seed, checkpoint_every, device, *, replay_final_only=False):
    runtime = env.j2_world.runtime
    tracker = env.reward_tracker
    reward_version = getattr(env, "reward_version", REWARD_VERSION)
    hashes = source_hashes()
    reward_source = {R0_VERSION: "j2_r0.py", SPEED_STALLED_VERSION: "j2_speed_stalled.py",
                     HISTORICAL_REWARD_VERSION: "j2_historical_reward.py",
                     IMPLICIT_REWARD_VERSION: "j2_implicit_reward.py",
                     NONLINEAR_REWARD_VERSION: "j2_nonlinear_reward.py"}.get(reward_version)
    if reward_source:
        hashes[f"src/{reward_source}"] = sha256(Path(__file__).with_name(reward_source))
    if reward_version == IMPLICIT_REWARD_VERSION:
        hashes["src/j2_nonlinear_reward.py"] = sha256(Path(__file__).with_name("j2_nonlinear_reward.py"))
    if reward_version in (NONLINEAR_REWARD_VERSION, IMPLICIT_REWARD_VERSION):
        hashes["src/j2_historical_reward.py"] = sha256(Path(__file__).with_name("j2_historical_reward.py"))
    legal = runtime.get("action_version") == LEGAL_ACTION_VERSION
    if legal:
        hashes["src/j2_first_legal.py"] = sha256(Path(__file__).with_name("j2_first_legal.py"))
    return {**model_contract(trainer.actor.variant, legal, trainer.critic.mode), "sac": asdict(trainer.config), "train_seed": seed,
            "reward_version": reward_version, "reward_config": asdict(tracker.config),
            **({"reward_parameters": dict(env.reward_parameters)} if reward_source else {}),
            "reward_protocol": asdict(tracker.protocol),
            "termination_version": getattr(env, "termination_version", TERMINATION_VERSION),
            "max_active_steps": env.max_active_steps,
            "traffic": {"strategy": TRAFFIC_STRATEGY, "seed": seed, "config_seed": env.j2_world.config_seed,
                        **{key: runtime[key] for key in ("config_sha256", "net_sha256", "input_route_sha256",
                                                         "route_sha256", "binary_sha256")}},
            "executor": {"sumo": VERSION, "route": list(EGO_ROUTE), "dt": .1, "resolution": .8,
                         "lateral_speed_max": 1.0, "speed_mode": env.speed_mode, "lane_change_mode": 0,
                         "lateral_period_steps": env.lateral_decision_interval_steps,
                         "lane_change_request": env.lane_change_request.settings(), "target": "R1",
                         "decision_intent_history": env.decision_intent_history,
                         "delay_max_steps": env.delay_buffer.max_delay},
            "scheduling": {"checkpoint_every": checkpoint_every, "online_evaluation": "disabled",
                           **({"replay_final_only": True} if replay_final_only else {})},
            "backend": backend_contract(device), "source_hashes": hashes}


def read_checkpoint(path):
    options = {"weights_only": True, "map_location": "cpu"}
    if "mmap" in signature(torch.load).parameters:
        options["mmap"] = True
    return torch.load(path, **options)


def validate_weights(state, expected_variant=None):
    variant = state.get("variant")
    version = state.get("version")
    if variant not in ("A", "B") or (expected_variant is not None and expected_variant != variant):
        raise ValueError("Incompatible J2 checkpoint variant")
    mode = state.get("critic_mode", "live")
    if mode not in CRITIC_STATE_DIMS:
        raise ValueError(f"Incompatible J2 critic_mode: {mode}")
    expected = model_contract(variant, state.get("action_version") == LEGAL_ACTION_VERSION, mode)
    if "critic_mode" not in state:
        expected.pop("critic_mode")
    if version == 1 and "kind" not in state:
        # Historical J2 evaluation checkpoints carry the same weights and observation layout.
        expected.pop("network_version")
        expected.pop("action_version")
    elif version != CHECKPOINT_VERSION or state.get("kind") not in ("evaluation", "resume", "final_snapshot"):
        raise ValueError("Incompatible J2 checkpoint format")
    if any(state.get(key) != value for key, value in expected.items()):
        raise ValueError("Incompatible J2 checkpoint observation layout, network or action semantics")
    return variant


def require_resume(state):
    if state.get("version") != CHECKPOINT_VERSION or state.get("kind") != "resume":
        raise ValueError("Full resume requires a versioned episode-boundary resume checkpoint")
    if not state.get("episode_boundary"):
        raise ValueError("J2 resume checkpoint is not at an episode boundary")


def episode_traffic(contract, episode_index):
    traffic = contract["traffic"]
    return {"strategy": traffic["strategy"], "seed": traffic["seed"] + episode_index,
            "episode_index": episode_index}


def validate_resume(state, contract):
    require_resume(state)
    validate_weights(state, contract["variant"])
    saved_contract = {"critic_mode": "live", **state["contract"]}
    if state.get("critic_mode", "live") != contract.get("critic_mode", "live"):
        raise ValueError("Incompatible J2 full resume: critic_mode")
    missing = sorted(key for key, value in contract.items() if saved_contract.get(key) != value)
    version = contract["reward_version"]
    if "source_hashes" in missing and state.get("reward_version") == version:
        hashes = contract["source_hashes"]
        if (contract.get("critic_mode", "live") == "live"
                and all(hashes.get(key) == value for key, value in CRITIC_MODE_ENTRY_HASHES.items())):
            hashes = {**hashes, **PRE_CRITIC_MODE_HASHES}
            if state["contract"].get("source_hashes") == hashes:
                missing.remove("source_hashes")
        if ("source_hashes" in missing and contract.get("action_version") == ACTION_VERSION
                and all(hashes.get(key) == value for key, value in PRE_CRITIC_MODE_HASHES.items())):
            hashes = {**hashes, **PRE_LEGAL_HASHES}
            if state["contract"].get("source_hashes") == hashes:
                missing.remove("source_hashes")
        if "source_hashes" in missing and version != IMPLICIT_REWARD_VERSION:
            from src.j2_implicit_reward import ENTRY_HASHES, PREVIOUS_ENTRY_HASHES
            if all(hashes.get(key) == value for key, value in ENTRY_HASHES.items()):
                previous = {**hashes, **PREVIOUS_ENTRY_HASHES}
                if state["contract"].get("source_hashes") == previous:
                    missing.remove("source_hashes")
        baseline = None
        if all(hashes.get(key) == value for key, value in HISTORICAL_ENTRY_HASHES.items()):
            baseline = hashes
        elif version != NONLINEAR_REWARD_VERSION and all(
            hashes.get(key) == value for key, value in NONLINEAR_COMPATIBLE_HASHES.items()
        ):
            baseline = {**hashes, **PRE_NONLINEAR_REWARD_HASHES, **HISTORICAL_ENTRY_HASHES}
        if baseline is not None and "source_hashes" in missing:
            predecessors = {
                REWARD_VERSION: (*LEGACY_ENTRY_PREDECESSORS, POST_R0_ENTRY_HASHES, SPEED_STALLED_ENTRY_HASHES),
                R0_VERSION: (POST_R0_ENTRY_HASHES, SPEED_STALLED_ENTRY_HASHES),
                SPEED_STALLED_VERSION: (SPEED_STALLED_ENTRY_HASHES,),
            }.get(version, ())
            if any(state["contract"].get("source_hashes") == {**baseline, **prior}
                   for prior in ({}, *predecessors)):
                missing.remove("source_hashes")
    missing += [key for key in ("reward_version", "termination_version", "sac", "train_seed")
                if state.get(key) != contract[key] and key not in missing]
    if state.get("reward_parameters") != contract.get("reward_parameters") and "reward_parameters" not in missing:
        missing.append("reward_parameters")
    if missing:
        details = ", ".join(missing)
        if "source_hashes" in missing:
            saved = state["contract"].get("source_hashes", {})
            actual = contract["source_hashes"]
            changed = sorted(k for k in saved.keys() | actual.keys() if saved.get(k) != actual.get(k))
            details += " (" + ", ".join(changed) + ")"
        raise ValueError("Incompatible J2 full resume: " + details)
    progress = state["progress"]
    traffic = state["next_traffic"]
    replay = state["replay"]
    steps = progress["steps"]
    expected = episode_traffic(contract, progress["episodes"])
    if (traffic != expected or progress["episodes"] <= 0 or progress["episodes"] > steps
            or progress["warmup_steps"] != min(steps, contract["sac"]["learning_starts"])
            or replay["size"] != min(steps, contract["sac"]["replay_capacity"])
            or replay["position"] != steps % contract["sac"]["replay_capacity"]
            or progress["replay_size"] != replay["size"]
            or any(progress[key] <= steps for key in ("next_resume_step", "next_eval_checkpoint_step"))):
        raise ValueError("Invalid J2 resume progress, replay cursor or next traffic state")


def capture_rng(warmup, device):
    algorithm, keys, pos, cached, value = np.random.get_state()
    return {"python": random.getstate(), "numpy": [algorithm, keys.tolist(), pos, cached, value],
            "torch_cpu": torch.random.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.device(device).type == "cuda" else [],
            "warmup": deepcopy(warmup.bit_generator.state)}


def restore_rng(state, warmup, device):
    name, keys, pos, cached, value = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, cached, value))
    if torch.device(device).type == "cuda":
        if len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("J2 resume CUDA RNG device count differs")
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    torch.random.set_rng_state(state["torch_cpu"])
    warmup.bit_generator.state = deepcopy(state["warmup"])


def evaluation_payload(trainer, progress, runtime, seed):
    reward_version = runtime.get("reward_version", REWARD_VERSION)
    contract = model_contract(trainer.actor.variant, runtime.get("action_version") == LEGAL_ACTION_VERSION, trainer.critic.mode)
    return {"version": CHECKPOINT_VERSION, "kind": "evaluation", **contract,
            "sac": asdict(trainer.config), "reward_version": reward_version,
            "termination_version": runtime.get("termination_version", TERMINATION_VERSION),
            **({"reward_parameters": dict(runtime["reward_parameters"])} if "reward_parameters" in runtime else {}),
            "runtime": runtime, "train_seed": seed, "progress": dict(progress), "actor": trainer.actor.state_dict()}


def _training_payload(trainer, replay, progress, contract, runtime, warmup, device):
    return {**evaluation_payload(trainer, progress, runtime, contract["train_seed"]),
            "contract": contract, "critic": trainer.critic.state_dict(),
            "target_critic": trainer.target_critic.state_dict(), "alpha": float(trainer.log_alpha.detach().exp()),
            "log_alpha": trainer.log_alpha.detach(), "replay": replay.state_dict(), "rng": capture_rng(warmup, device),
            "optimizers": {name: getattr(trainer, f"{name}_optimizer").state_dict()
                           for name in ("actor", "critic", "alpha")}}


def resume_payload(trainer, replay, progress, contract, runtime, warmup, device, collector):
    if (collector.pending is not None or collector.env.observation_snapshot() is not None
            or not collector.env.terminations["ego"] or collector.env.terminal_reasons["ego"] is None):
        raise RuntimeError("Full checkpoint requires a settled episode boundary")
    return {**_training_payload(trainer, replay, progress, contract, runtime, warmup, device),
            "kind": "resume", "episode_boundary": True,
            "next_traffic": episode_traffic(contract, progress["episodes"])}


def final_snapshot_payload(trainer, replay, progress, contract, runtime, warmup, device, collector):
    env = collector.env
    if env.terminations["ego"]:
        return resume_payload(trainer, replay, progress, contract, runtime, warmup, device, collector)
    frame = env.observation_snapshot()
    if collector.pending is not None or frame is None or progress["steps"] <= 0:
        raise RuntimeError("Final snapshot requires a flushed cutoff transition with a real successor")
    slot = (replay.position - 1) % replay.capacity
    if replay.data["terminated"][slot] or not replay.data["truncated"][slot]:
        raise RuntimeError("Expected a truncated final transition at a mid-episode cutoff")
    return {**_training_payload(trainer, replay, progress, contract, runtime, warmup, device),
            "kind": "final_snapshot", "episode_boundary": False,
            "cutoff": {"episode_index": progress["episodes"], "next_active_step": frame.active_step,
                       "simulation_time_s": frame.simulation_time},
            "resume_mode": "unavailable_without_live_sumo_state"}


def restore_training(state, trainer, replay):
    for name in ("actor", "critic", "target_critic"):
        getattr(trainer, name).load_state_dict(state[name], strict=True)
    with torch.no_grad():
        trainer.log_alpha.copy_(state["log_alpha"])
    for name in ("actor", "critic", "alpha"):
        getattr(trainer, f"{name}_optimizer").load_state_dict(state["optimizers"][name])
    replay.load_state_dict(state["replay"])


def save_checkpoint(path, state, *, rotate=False):
    start = perf_counter()
    if rotate:
        # Publish a fully written candidate only after preserving the current generation.
        candidate = path.with_name(f".{path.name}.{uuid4().hex}.candidate")
        atomic_write(candidate, lambda stream: torch.save(state, stream))
        if path.exists():
            backup = path.with_name(f".{path.name}.{uuid4().hex}.backup")
            os.link(path, backup)
            os.replace(backup, path.with_name("resume-previous.pt"))
        os.replace(candidate, path)
    else:
        atomic_write(path, lambda stream: torch.save(state, stream))
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "seconds": perf_counter() - start}
