"""Train or evaluate either J2 single-Ego policy with the frozen executor."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np
import torch

from src.agents.j2_policy import ACTION_SCALE, CRITIC_STATE_DIMS, POLICY_WIDTHS, J2Actor
from src.agents.j2_replay import J2Replay
from src.agents.j2_sac import J2SAC, J2SACConfig
from src.envs.control import parse_action
from src.envs.j2_learning import J2Collector, J2LearningEnv, REWARD_VERSION, TERMINATION_VERSION
from src.envs.j2_driving_evaluation import DrivingEvaluation
from src.experiment_tracking import git_metadata, sha256
from src.j2_checkpoint import (
    episode_traffic, evaluation_payload, final_snapshot_payload, read_checkpoint, require_resume,
    restore_rng, restore_training, resume_payload, save_checkpoint, training_contract, validate_resume,
    validate_weights,
)
from src.j2_first_legal import ACTION_VERSION as LEGAL_ACTION_VERSION, FirstLegalEnv, LegalFrame, LegalReplay, map_proposal
from src.j2_historical_reward import (
    HISTORICAL_REWARD_PARAMETERS, HISTORICAL_REWARD_VERSION, J2HistoricalRewardEnv,
)
from src.j2_implicit_reward import IMPLICIT_REWARD_PARAMETERS, IMPLICIT_REWARD_VERSION, J2ImplicitRewardEnv
from src.j2_nonlinear_reward import (
    NONLINEAR_REWARD_PARAMETERS, NONLINEAR_REWARD_VERSION, J2NonlinearRewardEnv,
)
from src.j2_r0 import J2R0Env, R0Parameters, R0_VERSION
from src.j2_speed_stalled import J2SpeedStalledEnv, SPEED_STALLED_VERSION


def load_policy(path, device, expected_variant=None):
    return _policy_from_checkpoint(read_checkpoint(path), device, expected_variant)


def _policy_from_checkpoint(checkpoint, device, expected_variant):
    variant = validate_weights(checkpoint, expected_variant)
    actor = J2Actor(variant).to(device)
    actor.load_state_dict(checkpoint["actor"], strict=True)
    return actor.eval(), checkpoint["progress"]


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _append_json(stream, value):
    stream.write(json.dumps(value, allow_nan=False) + "\n")
    stream.flush()


def _training_source(manifest):
    if manifest is None:
        return git_metadata()
    source = json.loads(manifest.read_text())
    commit = source["commit"]
    if (len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit)
            or type(source["dirty"]) is not bool):
        raise ValueError("Invalid snapshot source manifest")
    return dict(commit=commit, dirty=source["dirty"], manifest_sha256=sha256(manifest),
                source_checksums_sha256=sha256(manifest.with_name("snapshot.sha256")))


@torch.inference_mode()
def policy_action(actor, frame, device, *, deterministic):
    observation = torch.tensor(frame.observation.actor, device=device).unsqueeze(0)
    mask = torch.tensor([frame.lateral_mask], device=device, dtype=torch.bool)
    action = actor(observation, mask, deterministic=deterministic).raw_action[0].cpu().numpy()
    return map_proposal(frame, action) if isinstance(frame, LegalFrame) else action


def warmup_action(rng, frame):
    action = np.zeros(2, dtype=np.float32)
    action[0] = rng.uniform(-ACTION_SCALE, ACTION_SCALE)
    if frame.lateral_mask:
        action[1] = rng.uniform(-ACTION_SCALE, ACTION_SCALE)
    return map_proposal(frame, action) if isinstance(frame, LegalFrame) else action


class EpisodeLog:
    def __init__(self):
        self.reward = 0.0
        self.steps = 0
        self.lateral_steps = 0
        self.counts = Counter()
        self.reason = None
        self.speed_sum = 0.0
        self.action_values = [[], []]
        self.legal_before = []
        self.pre_step_terminal = 0
        self.stopped_steps = self.low_speed_steps = self.low_speed_run = self.longest_low_speed_run = 0

    def record(self, step, frame, episode, global_step):
        self.reward += step.reward
        self.reason = step.info["terminal_reason"]
        self.counts.update(f"physical_{event['event']}" for event in step.info["lateral_control_events"])
        intent = step.info["lateral_control_intent"]
        if step.advanced:
            self.steps += 1
            self.lateral_steps += frame.lateral_mask
            speed = float(frame.observation.critic[2])
            self.speed_sum += speed
            self.stopped_steps += speed <= .1
            self.low_speed_steps += speed < 1.0
            self.low_speed_run = self.low_speed_run + 1 if speed < 1.0 else 0
            self.longest_low_speed_run = max(self.longest_low_speed_run, self.low_speed_run)
            self.action_values[0].append(step.action[0])
            if frame.lateral_mask:
                self.action_values[1].append(step.action[1])
                if isinstance(frame, LegalFrame):
                    self.legal_before.append(frame.mapping_log["before"])
                    lo, hi = frame.bounds
                    for stage in ("before", "after"):
                        direction = parse_action((0., frame.mapping_log[stage]))[1]
                        label = {-1: "right", 0: "keep", 1: "left"}[direction]
                        self.counts[f"{stage}_{label}"] += 1
                        illegal = (direction < 0 and lo != -ACTION_SCALE) or (direction > 0 and hi != ACTION_SCALE)
                        self.counts[f"{stage}_static_illegal"] += int(illegal)
                disposition = intent["disposition"]
                self.counts[f"intent_{disposition}"] += 1
                self.counts["requested"] += bool(intent["actor_direction"])
                self.counts["submitted"] += intent["request_id"] is not None
                self.counts["overwritten"] += intent["overwritten_request_id"] is not None
                self.counts["deduplicated"] += disposition.startswith("duplicate_")
                self.counts["rejected"] += bool(intent["actor_direction"] and intent["request_id"] is None
                                                and not disposition.startswith("duplicate_"))
        else:
            self.pre_step_terminal += 1
        return {"episode": episode, "control_step": global_step, "agent_step": frame.observation.active_step,
                "time": frame.observation.simulation_time, "lateral_mask": frame.lateral_mask,
                "raw_action": step.raw_action.tolist(), "effective_action": step.action.tolist() if step.advanced else None,
                **({"legal_mapping": frame.mapping_log} if isinstance(frame, LegalFrame) else {}),
                "reward": step.reward, "terminal_reason": self.reason, "pre_step_terminal": not step.advanced,
                **({"implicit_reward_state": step.info["implicit_reward_state"]}
                   if "implicit_reward_state" in step.info else {}),
                "intent": intent, "control": step.info["evaluation_metrics"],
                **({"reward_events": step.info["reward_events"]} if "reward_events" in step.info else {}),
                **({"stalled": step.info["stalled_shadow"]} if "stalled_shadow" in step.info else {}),
                "events": step.info["lateral_control_events"], "reward_components": step.info["reward_components"]}

    def summary(self, env, episode, global_step):
        reward_summary = env.reward_summary()
        return {"episode": episode, "control_step": global_step, "episode_steps": self.steps,
                "episode_reward": self.reward, "reward_components": reward_summary["reward_components"]["ego"],
                **({"implicit_driving_metrics": reward_summary["implicit_driving_metrics"]}
                   if "implicit_driving_metrics" in reward_summary else {}),
                "team_reward": reward_summary["team_reward"],
                "terminal_reason": self.reason or "Budget Cutoff", "pre_step_terminals": self.pre_step_terminal,
                "lateral_decisions": self.lateral_steps, "duration_s": self.steps * .1,
                "travel_time_s": self.steps * .1 if self.reason == "Arrived" else None,
                "mean_speed_mps": self.speed_sum / self.steps, "counts": dict(self.counts),
                "stopped_time_s": self.stopped_steps * .1, "low_speed_time_s": self.low_speed_steps * .1,
                "longest_low_speed_s": self.longest_low_speed_run * .1,
                **({"legal_mapping": {
                    "before_mean": float(np.mean(self.legal_before)), "before_std": float(np.std(self.legal_before)),
                    **{stage + "_illegal_per_nonzero": (
                        self.counts[stage + "_static_illegal"] / n if n else None)
                       for stage in ("before", "after")
                       for n in [self.counts[stage + "_left"] + self.counts[stage + "_right"]]}
                }} if self.legal_before else {}),
                "action_distribution": {
                    name: dict(mean=float(np.mean(values)), std=float(np.std(values)),
                               min=float(min(values)), max=float(max(values)), count=len(values)) if values else None
                    for name, values in zip(("longitudinal", "lateral_due"), self.action_values)
                }}


def _make_env(args, *, driving_evaluation=None, allow_sumo_seed_override=False):
    driving = getattr(args, "driving_evaluation_window", None)
    parameters = getattr(args, "r0_parameters", None)
    if driving:
        driving_evaluation = DrivingEvaluation(args.output / "driving", *driving)
    if parameters is not None:
        env_type = J2R0Env
    elif getattr(args, "reward_version", None) == HISTORICAL_REWARD_VERSION:
        env_type = J2HistoricalRewardEnv
    elif getattr(args, "reward_version", None) == IMPLICIT_REWARD_VERSION:
        env_type = FirstLegalEnv if getattr(args, "legal_actions", False) else J2ImplicitRewardEnv
    elif getattr(args, "reward_version", None) == NONLINEAR_REWARD_VERSION:
        env_type = J2NonlinearRewardEnv
    elif getattr(args, "reward_version", None) == SPEED_STALLED_VERSION:
        env_type = J2SpeedStalledEnv
    else:
        env_type = J2LearningEnv
    return env_type(args.config, args.sumo_binary, args.output / "sumo", route_sha256=args.route_sha256,
                    max_active_steps=getattr(args, "max_active_steps", 2500),
                    driving_evaluation=driving_evaluation, allow_sumo_seed_override=allow_sumo_seed_override,
                    **({"parameters": parameters} if parameters is not None else {}))


def _resolve_reward(args, checkpoint=None):
    saved = checkpoint or {}
    version = getattr(args, "reward_version", None) or saved.get("reward_version", REWARD_VERSION)
    cost = getattr(args, "time_cost_per_second", None)
    saved_legal = saved.get("action_version") == LEGAL_ACTION_VERSION
    if getattr(args, "legal_actions", None) is None:
        args.legal_actions = saved_legal
    if args.legal_actions and version != IMPLICIT_REWARD_VERSION:
        raise ValueError("First-Legal requires the Original First implicit reward")
    if getattr(args, "resume", None) and args.legal_actions != saved_legal:
        raise ValueError("Cannot resume Replay across action domains")
    args.reward_version = version
    if version == R0_VERSION:
        if cost is None and saved.get("reward_version") == R0_VERSION:
            cost = saved.get("reward_parameters", {}).get("time_cost_per_second")
        if cost is None:
            raise ValueError("Fresh R0 requires --time-cost-per-second")
        args.r0_parameters = R0Parameters(cost)
    elif version in (REWARD_VERSION, SPEED_STALLED_VERSION, HISTORICAL_REWARD_VERSION,
                     NONLINEAR_REWARD_VERSION, IMPLICIT_REWARD_VERSION) and cost is None:
        if (version == saved.get("reward_version") == HISTORICAL_REWARD_VERSION
                and saved.get("reward_parameters") != HISTORICAL_REWARD_PARAMETERS):
            raise ValueError("Incompatible historical J2 reward parameters")
        if (version == saved.get("reward_version") == NONLINEAR_REWARD_VERSION
                and saved.get("reward_parameters") != NONLINEAR_REWARD_PARAMETERS):
            raise ValueError("Incompatible nonlinear J2 reward parameters")
        if (version == saved.get("reward_version") == IMPLICIT_REWARD_VERSION
                and saved.get("reward_parameters") != IMPLICIT_REWARD_PARAMETERS):
            raise ValueError("Incompatible implicit J2 reward parameters")
        args.r0_parameters = None
    else:
        raise ValueError("Time cost is only supported with the R0 reward version")


def _resolve_training(args, state):
    saved = state["contract"] if args.resume else {}
    saved_mode = saved.get("critic_mode", "live")
    args.critic_mode = getattr(args, "critic_mode", None) or saved_mode
    if args.resume and args.critic_mode != saved_mode:
        raise ValueError("Incompatible J2 full resume: critic_mode")
    defaults = dict(seed=saved.get("train_seed", 42), max_active_steps=saved.get("max_active_steps", 2500),
                    checkpoint_every=saved.get("scheduling", {}).get("checkpoint_every", 500_000),
                    device=saved.get("backend", {}).get("device", "cpu"))
    args.variant = validate_weights(state, args.variant) if state is not None else args.variant
    if args.variant is None:
        raise ValueError("Fresh J2 training requires --variant")
    for key, fallback in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, fallback)
    if args.resume and args.torch_threads is None:
        torch.set_num_threads(saved["backend"]["threads"])
    previous = state["progress"]["steps"] if args.resume else 0
    if args.additional_steps is not None:
        if not args.resume or args.additional_steps < 1:
            raise ValueError("--additional-steps requires --resume and a positive budget")
        args.steps = previous + args.additional_steps
    if args.steps <= previous or args.checkpoint_every < 1 or args.max_active_steps < 1:
        raise ValueError("Require a cumulative budget beyond the saved step and positive intervals")
    if args.pause_after_episode is not None and args.pause_after_episode <= (state["progress"]["episodes"] if args.resume else 0):
        raise ValueError("Pause episode must be beyond the completed episode count")
    if getattr(args, "replay_final_only", None) is None:
        args.replay_final_only = saved.get("scheduling", {}).get("replay_final_only", False)
    if args.replay_final_only and args.pause_after_episode is not None:
        raise ValueError("Final-only Replay requires reaching the requested step budget")
    values = {**asdict(J2SACConfig()), **saved.get("sac", {})}
    values.update({key: getattr(args, key) for key in values if getattr(args, key) is not None})
    allowed_gamma = (.99, .995) if getattr(args, "r0_parameters", None) is not None else (.99,)
    if values["gamma"] not in allowed_gamma:
        raise ValueError("J2 legacy requires gamma=0.99; R0 also supports explicit gamma=0.995")
    return J2SACConfig(**values)


def _initial_progress(interval):
    return dict(steps=0, updates=0, episodes=0, replay_size=0, warmup_steps=0,
                next_resume_step=interval, next_eval_checkpoint_step=interval,
                statistics={"task_outcomes": {}, "episode_reward_sum": 0.0,
                            "stopped_time_s": 0.0, "low_speed_time_s": 0.0})


def _accumulate_episode(progress, episode):
    stats = progress["statistics"]
    outcomes = stats["task_outcomes"]
    reason = episode["terminal_reason"]
    outcomes[reason] = outcomes.get(reason, 0) + 1
    stats["episode_reward_sum"] += episode["episode_reward"]
    for field in ("stopped_time_s", "low_speed_time_s"):
        stats[field] += episode[field]


def _write_eval_checkpoint(path, trainer, progress, env, seed, stream):
    evidence = save_checkpoint(path, evaluation_payload(trainer, progress, env.j2_world.runtime, seed))
    _append_json(stream, dict(event="save_evaluation", step=progress["steps"], **evidence))


def _log_step(stream, episode_log, result, frame, progress, env, trace):
    row = episode_log.record(result, frame, progress["episodes"] + 1, progress["steps"])
    row["traffic_seed"] = env.j2_world.seed
    if trace:
        row.update(actor_obs=frame.observation.actor.tolist(), critic_obs=frame.observation.critic.tolist())
    _append_json(stream, row)


def _run_training(args, trainer, replay, env, collector, rng, progress, contract, load_evidence):
    cfg = trainer.config
    interval = args.checkpoint_every
    committed = progress["steps"]
    collector.reset(seed=episode_traffic(contract, progress["episodes"])["seed"])
    episode_log = EpisodeLog()
    print(f"J2 {args.variant} | SUMO {env.j2_world.runtime['version']} | steps={committed}→{args.steps}"
          f" | next episode={progress['episodes'] + 1}", flush=True)
    with ((args.output / "steps.jsonl").open("x") as step_log,
          (args.output / "updates.jsonl").open("x") as update_log,
          (args.output / "episodes.jsonl").open("x") as episode_stream,
          (args.output / "checkpoints.jsonl").open("x") as checkpoint_log):
        if load_evidence is not None:
            _append_json(checkpoint_log, load_evidence)
        while progress["steps"] < args.steps:
            frame = env.decision_frame()
            raw = (warmup_action(rng, frame) if progress["warmup_steps"] < cfg.learning_starts
                   else policy_action(trainer.actor, frame, args.device, deterministic=False))
            result = collector.step(frame, raw)
            progress["steps"] += result.advanced
            steps = progress["steps"]
            progress["warmup_steps"] = min(steps, cfg.learning_starts)
            _log_step(step_log, episode_log, result, frame, progress, env, args.trace_resume)
            ready = result.transitions
            if steps == args.steps and not result.done:
                if env.has_pre_action_missed_exit():
                    # Settle the task event without another effective action or policy sample.
                    frame = env.decision_frame()
                    result = collector.step(frame, (0, 0))
                    if result.advanced or not result.done:
                        raise RuntimeError("Expected a task termination at the budget boundary")
                    _log_step(step_log, episode_log, result, frame, progress, env, args.trace_resume)
                    ready += result.transitions
                else:
                    ready += collector.budget_cutoff()

            for transition in ready:
                replay.add(transition)
                committed += 1
                progress["replay_size"] = len(replay)
                if committed >= cfg.learning_starts and len(replay) >= cfg.batch_size and committed % cfg.train_every == 0:
                    batch, indices = replay.sample(cfg.batch_size, args.device, return_indices=True)
                    metrics = trainer.update(batch)
                    progress["updates"] += 1
                    row = {"update": progress["updates"], "transition": committed, "environment_steps": steps,
                           "replay_size": len(replay), "replay_lateral_fraction": replay.lateral_count / len(replay), **metrics}
                    if args.trace_resume:
                        row["replay_indices"] = indices.tolist()
                    _append_json(update_log, row)
                if committed >= progress["next_eval_checkpoint_step"]:
                    progress["next_eval_checkpoint_step"] += interval
                    _write_eval_checkpoint(args.output / f"step-{committed}.pt", trainer,
                                           {**progress, "steps": committed}, env, args.seed, checkpoint_log)

            if result.done or steps == args.steps:
                summary = episode_log.summary(env, progress["episodes"] + 1, steps)
                summary["traffic_seed"] = env.j2_world.seed
                _append_json(episode_stream, summary)
            if result.done:
                if committed != steps or collector.pending is not None:
                    raise RuntimeError("J2 episode ended before all effective transitions were committed")
                real_boundary = ready[-1].terminated
                if real_boundary:
                    progress["episodes"] += 1
                    _accumulate_episode(progress, summary)
                pause = real_boundary and progress["episodes"] == args.pause_after_episode
                if (not args.replay_final_only and real_boundary
                        and (steps >= progress["next_resume_step"] or pause or steps == args.steps)):
                    if steps >= progress["next_resume_step"]:
                        progress["next_resume_step"] = (steps // interval + 1) * interval
                    payload = resume_payload(trainer, replay, progress, contract, env.j2_world.runtime,
                                             rng, args.device, collector)
                    evidence = save_checkpoint(args.output / "resume-latest.pt", payload, rotate=True)
                    _append_json(checkpoint_log, dict(event="save_resume", step=steps, episode=progress["episodes"], **evidence))
                    if args.trace_resume:
                        print(f"Saved full resume at step {steps} episode {progress['episodes']}", flush=True)
                if pause:
                    break
                if steps < args.steps:
                    collector.reset(seed=episode_traffic(contract, progress["episodes"])["seed"])
                    episode_log = EpisodeLog()

        if committed != progress["steps"]:
            raise RuntimeError("J2 replay count differs from effective control steps")
        if args.replay_final_only:
            if committed != args.steps:
                raise RuntimeError("Final-only Replay requires reaching the requested step budget")
            progress["next_resume_step"] = (committed // interval + 1) * interval
            payload = final_snapshot_payload(trainer, replay, progress, contract, env.j2_world.runtime,
                                             rng, args.device, collector)
            evidence = save_checkpoint(args.output / "final-training.pt", payload)
            _append_json(checkpoint_log, dict(event="save_final_training", step=committed, kind=payload["kind"],
                                              episode_boundary=payload["episode_boundary"], **evidence))
        _write_eval_checkpoint(args.output / "checkpoint.pt", trainer, progress, env, args.seed, checkpoint_log)


def train(args):
    checkpoint_path = args.resume or args.init_weights
    load_start = perf_counter()
    state = read_checkpoint(checkpoint_path) if checkpoint_path else None
    read_seconds = perf_counter() - load_start
    if args.resume:
        require_resume(state)
    _resolve_reward(args, state if args.resume else None)
    cfg = _resolve_training(args, state)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    trainer = J2SAC(args.variant, cfg, args.device, critic_mode=args.critic_mode)
    if args.init_weights and (args.legal_actions or state.get("action_version") == LEGAL_ACTION_VERSION):
        raise ValueError("First-Legal comparisons require fresh initialization and independent replay")
    replay = (LegalReplay if args.legal_actions else J2Replay)(cfg.replay_capacity, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    env = _make_env(args, allow_sumo_seed_override=True)
    collector = J2Collector(env)
    try:
        env.j2_world.runtime["max_active_steps"] = env.max_active_steps
        contract = training_contract(trainer, env, args.seed, args.checkpoint_every, args.device,
                                     replay_final_only=args.replay_final_only)
        progress = _initial_progress(args.checkpoint_every)
        load_evidence = None
        if checkpoint_path:
            restore_start = perf_counter()
            if args.resume:
                validate_resume(state, contract)
                restore_training(state, trainer, replay)
                progress = state["progress"]
                restore_rng(state["rng"], rng, args.device)
            else:
                trainer.actor.load_state_dict(state["actor"], strict=True)
            load_evidence = dict(event="load_resume" if args.resume else "initialize_weights", step=progress["steps"],
                                 episodes=progress["episodes"], path=str(checkpoint_path.resolve()),
                                 bytes=checkpoint_path.stat().st_size, seconds=read_seconds + perf_counter() - restore_start)
        del state
        start_step = progress["steps"]
        _write_json(args.output / "config.json", {"contract": contract,
                    "source": _training_source(getattr(args, "source_manifest", None)),
                    "traffic_input": env.j2_world.runtime, "parameters": trainer.actor.parameter_counts(),
                    "start_step": start_step, "start_episode": progress["episodes"], "target_steps": args.steps,
                    "start_traffic": episode_traffic(contract, progress["episodes"]),
                    "additional_steps_planned": args.steps - start_step, "checkpoint_input": load_evidence})
        _run_training(args, trainer, replay, env, collector, rng, progress, contract, load_evidence)
        _write_json(args.output / "summary.json", progress)
        print(json.dumps(progress), flush=True)
    finally:
        env.close()


def evaluation_record(args, checkpoint, env):
    manifest = getattr(args, "source_manifest", None)
    try:
        source = _training_source(manifest)
    except subprocess.CalledProcessError:
        if manifest is not None:
            raise
        source = {"commit": None, "dirty": None}
    root = Path(__file__).resolve().parent
    source["python_sha256"] = {str(path.relative_to(root)): sha256(path)
                               for path in sorted(root.rglob("*.py"))}
    contract = checkpoint.get("contract", {})
    runtime = env.j2_world.runtime
    return {
        "checkpoint_sha256": sha256(args.checkpoint),
        "training_critic_mode": checkpoint.get("critic_mode", "live"),
        "training_seed": checkpoint.get("train_seed"),
        "training_steps": checkpoint["progress"]["steps"],
        "training_reward_version": checkpoint.get("reward_version"),
        "training_action_version": checkpoint.get("action_version"),
        "evaluation_legal_actions": isinstance(env, FirstLegalEnv),
        "training_max_active_steps": contract.get("max_active_steps", checkpoint.get("runtime", {}).get("max_active_steps")),
        "evaluation_seed": runtime["seed"],
        "evaluation_max_active_steps": env.max_active_steps,
        "evaluation_reward_version": args.reward_version,
        "evaluation_reward_parameters": getattr(env, "reward_parameters", {}),
        "evaluation_reward_config": asdict(env.reward_tracker.config),
        "evaluation_reward_protocol": asdict(env.reward_tracker.protocol),
        "evaluation_termination_version": getattr(env, "termination_version", TERMINATION_VERSION),
        "evaluation_source": source,
    }


def evaluate(args):
    checkpoint = read_checkpoint(args.checkpoint)
    _resolve_reward(args, checkpoint)
    actor, progress = _policy_from_checkpoint(checkpoint, args.device, args.variant)
    args.output.mkdir(parents=True, exist_ok=False)
    env = _make_env(args)
    collector = J2Collector(env)
    episode = EpisodeLog()
    steps = 0
    try:
        record = evaluation_record(args, checkpoint, env)
        collector.reset()
        with (args.output / "steps.jsonl").open("w") as stream:
            while True:
                frame = env.decision_frame()
                result = collector.step(frame, policy_action(actor, frame, args.device, deterministic=True))
                steps += result.advanced
                _append_json(stream, episode.record(result, frame, 1, steps))
                if result.done:
                    break
        summary = {**record, "variant": actor.variant, "checkpoint": str(args.checkpoint.resolve()), "progress": progress,
                   "runtime": env.j2_world.runtime, **episode.summary(env, 1, steps)}
        _write_json(args.output / "summary.json", summary)
        print(f"J2 {actor.variant} deterministic evaluation | {summary['terminal_reason']} | steps={steps}", flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--variant", choices=POLICY_WIDTHS)
        for option in ("config", "sumo-binary", "output"):
            command.add_argument(f"--{option}", type=Path, required=True)
        command.add_argument("--route-sha256")
        command.add_argument("--reward-version", choices=(REWARD_VERSION, R0_VERSION, SPEED_STALLED_VERSION,
                                                          HISTORICAL_REWARD_VERSION, NONLINEAR_REWARD_VERSION,
                                                          IMPLICIT_REWARD_VERSION))
        command.add_argument("--legal-actions", action=argparse.BooleanOptionalAction, default=None,
                             help="Use the zero-centered static action domain with j2_reward_implicit_v2")
        command.add_argument("--time-cost-per-second", type=float)
        command.add_argument("--device")
        command.add_argument("--torch-threads", type=int, help="Limit PyTorch intra-op CPU threads for this process")
        command.add_argument("--source-manifest", type=Path, help="Source snapshot metadata for non-Git deployments")
        if name == "evaluate":
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--driving-evaluation-window", type=float, nargs=2,
                                 metavar=("BEFORE_S", "AFTER_S"),
                                 help="Record J2 driving evaluation with the specified speed windows in seconds")
        else:
            command.add_argument("--critic-mode", choices=CRITIC_STATE_DIMS,
                                 help="Twin-Q observation mode (fresh default: live; resume: saved mode)")
            budget = command.add_mutually_exclusive_group(required=True)
            budget.add_argument("--steps", type=int, help="Cumulative effective control-step budget")
            budget.add_argument("--additional-steps", type=int, help="Additional effective steps after --resume")
            starting_point = command.add_mutually_exclusive_group()
            starting_point.add_argument("--resume", type=Path, help="Restore a complete episode-boundary checkpoint")
            starting_point.add_argument("--init-weights", type=Path, help="Start fresh training from compatible Actor weights")
            command.add_argument("--seed", type=int, help="Model RNG seed and first training SUMO seed (default 42)")
            command.add_argument("--checkpoint-every", type=int, help="Save periodically (default 500,000 active steps)")
            command.add_argument("--max-active-steps", type=int, help="Task time limit (default 2,500; smaller for diagnostics)")
            command.add_argument("--pause-after-episode", type=int, help="Exit after saving this completed episode")
            command.add_argument("--trace-resume", action="store_true", help="Log observations and replay sample slots")
            command.add_argument("--replay-final-only", action=argparse.BooleanOptionalAction, default=None,
                                 help="Save Replay and optimizer state only at the final step budget")
            for key, value in asdict(J2SACConfig()).items():
                command.add_argument("--" + key.replace("_", "-"), type=type(value))
    args = parser.parse_args()
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    if args.mode == "evaluate" and args.device is None:
        args.device = "cpu"
    (train if args.mode == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
