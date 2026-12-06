"""Learning adapter for the frozen J2 execution and observation contracts."""

from dataclasses import dataclass, replace
from math import isclose

import numpy as np

from src.agents.j2_replay import DecisionFrame, Transition
from src.envs.exit_rules import route_missed_before_step
from src.envs.j2_common import J2CommonEnv
from src.rewards.masac import MASACRewardConfig


REWARD_VERSION = "j2_driver_reward_v2_no_stalled"
TERMINATION_VERSION = "j2_task_timeout_terminal_v2"


class J2LearningEnv(J2CommonEnv):
    def __init__(self, config, binary, work_dir, *, route_sha256=None, max_active_steps=2500,
                 driving_evaluation=None, allow_sumo_seed_override=False, lateral_recovery=False):
        super().__init__(config, binary, work_dir, route_sha256=route_sha256, reward_config=MASACRewardConfig(),
                         driving_evaluation=driving_evaluation, allow_sumo_seed_override=allow_sumo_seed_override,
                         lateral_recovery=lateral_recovery)
        if max_active_steps < 1:
            raise ValueError("J2 task time limit must be positive")
        self.max_active_steps = max_active_steps

    def decision_frame(self):
        snapshot = self.observation_snapshot()
        control = self.control_state("ego")
        if snapshot is None or control is None or snapshot.active_step != control.active_step:
            raise RuntimeError("J2 action requires a current observation and control snapshot")
        return DecisionFrame(snapshot, control.lateral_decision_due)

    def has_pre_action_missed_exit(self):
        return self.active_steps["ego"] > 0 and route_missed_before_step(
            self.world.conn, "ego", self.route_lane_plans["ego"], self._route_lane_position("ego"),
        )


@dataclass(frozen=True)
class CollectedStep:
    transitions: tuple[Transition, ...]
    advanced: bool
    done: bool
    reward: float
    info: dict
    raw_action: np.ndarray
    action: np.ndarray


class J2Collector:
    """Hold one valid step for pre-action exit adjudication on the next call."""

    def __init__(self, env):
        self.env = env
        self.pending = None

    def reset(self, seed=None):
        if self.pending is not None:
            raise RuntimeError("Flush the prior episode before resetting J2 replay collection")
        if seed is None:
            return self.env.reset()
        return self.env.reset(seed=seed)

    def step(self, frame, raw_action):
        if frame.observation is not self.env.observation_snapshot():
            raise ValueError("Cannot act on a stale J2 observation")
        raw = np.asarray(raw_action, dtype=np.float32).copy()
        if raw.shape != (2,) or not np.isfinite(raw).all():
            raise ValueError("Expected a finite two-dimensional J2 action")
        action = raw.copy()
        if not frame.lateral_mask:
            action[1] = 0
        _, rewards, terminations, truncations, infos = self.env.step({"ego": raw})
        reward, info = float(rewards["ego"]), infos["ego"]
        advanced = not info["pre_step_terminal"]
        terminated = bool(terminations["ego"])
        truncated = bool(truncations["ego"] and not terminated)
        done = terminated or truncated
        elapsed = info["simulation_time"] - frame.observation.simulation_time
        if not isclose(elapsed, .1, abs_tol=1e-6):
            raise RuntimeError("J2 world did not advance exactly once")

        prior = self.pending
        if not advanced:
            if prior is None or not terminated or info["lateral_control_intent"] is not None:
                raise RuntimeError("Invalid J2 pre-action termination")
            self.pending = None
            terminal = replace(prior, reward=prior.reward + reward, terminated=True, next_frame=None)
            return CollectedStep((terminal,), False, True, reward, info, raw, action)

        intent = info["lateral_control_intent"]
        if (intent is None or intent["active_step"] != frame.observation.active_step
                or intent["lateral_decision_due"] != frame.lateral_mask):
            raise RuntimeError("J2 execution used a different decision frame")
        successor = None if terminated else self.env.decision_frame()
        current = Transition(frame, action, reward, successor, terminated, truncated)
        self.pending = None if done else current
        ready = ((prior,) if prior else ()) + ((current,) if done else ())
        return CollectedStep(ready, advanced, done, reward, info, raw, action)

    def budget_cutoff(self):
        if self.pending is None:
            return ()
        last = replace(self.pending, truncated=True)
        self.pending = None
        return (last,)
