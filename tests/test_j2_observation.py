"""Unit coverage for the single-Ego observation contract and encoder only."""

from dataclasses import replace
from io import BytesIO
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from traci.exceptions import TraCIException

from src.agents.j2_darom_encoder import J2AsyncDAROMEncoder
from src.agents.masac import GaussianActor
from src.envs.j2_common import FROZEN, J2CommonEnv
from src.envs.j2_observation import (
    J2_ASYNC_OBS_V1, lateral_features, observation_schema, remaining_d3_entry_distance,
)
from src.envs.lane_change_execution import LaneRequestState, LateralControlState
from src.rewards.masac import MASACRewardConfig


LEFT = LaneRequestState("left", "E76", 0, 1, 1, 100, 104)
RIGHT = LaneRequestState("right", "E76", 1, 0, -1, 101, 105)


def control(step=0, **updates):
    return replace(LateralControlState(
        active_step=step, interval_steps=5, cycle_phase=step % 5,
        lateral_decision_due=step % 5 == 0, road="E76", lateral_position=0.4,
        lateral_speed=0.75, request=None, request_phase="none", remaining_nominal_time=None,
        physical_phase="idle", physical_request=None, recent_request_id=None,
        recent_event_id=None, uncertainty_reason=None,
    ), **updates)


@pytest.mark.parametrize("phase,motion,request_phase,latest,position,speed,expected", [
    ("idle", None, "none", None, 0., 0., (0, 0)),
    ("waiting", None, "live", LEFT, 0., 0., (0, 1)),
    ("moving", LEFT, "live", LEFT, 1.55, .9, (1, 1)),
    ("moving", LEFT, "live", LEFT, -1.57, .9, (1, 1)),
    ("moving", LEFT, "live", RIGHT, -1.5, .7, (1, -1)),
    ("moving", LEFT, "expired", RIGHT, -.7, 0., (1, 0)),
    ("moving", RIGHT, "live", RIGHT, 1.7, -.8, (-1, -1)),
    ("idle", None, "live", LEFT, 0., 0., (0, 1)),
    ("unknown", LEFT, "unknown", replace(RIGHT, mapping_valid=False), .2, .5, (2, -1)),
    ("unknown", LEFT, "expired", replace(RIGHT, mapping_valid=False), .3, .5, (2, 0)),
])
def test_compact_control_states(phase, motion, request_phase, latest, position, speed, expected):
    state = control(9, physical_phase=phase, physical_request=motion, request=latest,
                    request_phase=request_phase, lateral_position=position, lateral_speed=speed)
    np.testing.assert_allclose(lateral_features(state), [position / 1.6, speed, *expected, .8])


def test_d3_entrance_query_and_failure():
    vehicle = Mock()
    vehicle.getDrivingDistance.side_effect = [102.5, 7.0, -1073741824, float("nan"), TraCIException("unavailable")]
    assert remaining_d3_entry_distance(vehicle, "ego", "E77") == 102.5
    assert remaining_d3_entry_distance(vehicle, "ego", ":J106_0") == 7.0
    assert remaining_d3_entry_distance(vehicle, "ego", "D3") == 0.0
    for _ in range(3):
        with pytest.raises(RuntimeError, match="D3 entry distance.*E77"):
            remaining_d3_entry_distance(vehicle, "ego", "E77")
    assert [call.args for call in vehicle.getDrivingDistance.call_args_list] == [("ego", "D3", 0.0, 0)] * 5


@pytest.mark.parametrize("delay", (0, 2, 20))
def test_paired_snapshot_is_independent_of_packet_age_and_reward_tracker(tmp_path, monkeypatch, delay):
    config = FROZEN / "easy" / "Antwerp_J2_easy-s44.sumocfg"
    snapshots = []
    for reward_config in (None, MASACRewardConfig()):
        env = J2CommonEnv(config, sys.executable, tmp_path, reward_config=reward_config)
        vehicle = Mock()
        env.world = SimpleNamespace(conn=SimpleNamespace(vehicle=vehicle))
        update = env.delay_buffer.update
        monkeypatch.setattr(env.delay_buffer, "update", lambda ego, obs: update(ego, obs, delay=delay))
        for step in range(7):
            state = control(step, lateral_position=step / 10)
            monkeypatch.setattr(env, "control_state", lambda ego: state)
            vehicle.getDrivingDistance.return_value = 802.5 - step
            traffic = np.full((31, 3), step + 1, dtype=np.float32)
            traffic[0] = (step, 1, 10.5)
            info = {"ego": {"status": "active", "simulation_time": 100 + step / 10}}
            if step:
                env.action_history.record("ego", (step, 0))
            env._update_policy_observations({"ego": traffic}, info)
            snapshot = env.observation_snapshot()
            assert (snapshot.actor.shape, snapshot.critic.shape) == ((139,), (98,))
            assert snapshot.active_step == step
            assert info["ego"]["observation_version"] == env.observation_version == J2_ASYNC_OBS_V1
            assert env.target_exit_dim == 0
            assert env.policy_observations["ego"] is snapshot.actor
            np.testing.assert_array_equal(snapshot.actor[:3], [802.5 - step, 1, 10.5])
            np.testing.assert_array_equal(snapshot.actor[:3], snapshot.critic[:3])
            np.testing.assert_array_equal(snapshot.actor[134:], snapshot.critic[93:])
            np.testing.assert_allclose(snapshot.actor[134:], [step / 16, .75, 0, 0, (step % 5) / 5])
            assert snapshot.actor[133] == snapshot.observation_age == min(delay, step)
            np.testing.assert_array_equal(snapshot.critic[3:93], step + 1)
            np.testing.assert_array_equal(snapshot.actor[3:93], max(1, step + 1 - delay))
            np.testing.assert_array_equal(snapshot.actor[93:133].reshape(20, 2)[snapshot.observation_age:], 0)
            assert not snapshot.actor.flags.writeable and not snapshot.critic.flags.writeable
            if reward_config is None:
                snapshots.append(snapshot)
            else:
                np.testing.assert_array_equal(snapshot.actor, snapshots[step].actor)
                np.testing.assert_array_equal(snapshot.critic, snapshots[step].critic)

        vehicle.getDrivingDistance.return_value = -1
        with pytest.raises(RuntimeError, match="invalid SUMO D3 entry distance"):
            env._update_policy_observations({"ego": traffic}, info)
        assert env.observation_snapshot() is None


def test_j2_encoder_slices_and_scales_all_inputs():
    encoder = J2AsyncDAROMEncoder()
    seen = {}

    def record(name):
        def hook(module, args):
            seen[name] = args[0].detach().clone()
        return hook

    for name in ("obs_encoder", "gru", "fusion"):
        getattr(encoder, name).register_forward_pre_hook(record(name))
    values = torch.arange(139, dtype=torch.float32)
    values[133] = 27
    values[134:] = torch.tensor([1.05, -.8, 2., -1., .2])
    assert encoder(values).shape == (1, 256)
    torch.testing.assert_close(seen["obs_encoder"][0, :6], values[:6] / torch.tensor([1000, 5, 30, 50, 20, 30]))
    torch.testing.assert_close(seen["gru"][0], values[93:133].reshape(20, 2).flip(0) / 5)
    torch.testing.assert_close(seen["fusion"][0, 128:], torch.cat((torch.tensor([1.35]), values[134:])))
    assert encoder(values.repeat(2, 1)).shape == (2, 256)
    with pytest.raises(ValueError, match="139 features"):
        encoder(values[:134])


def test_checkpoint_layout_rejects_same_size_legacy_and_wrong_schema():
    encoder = J2AsyncDAROMEncoder()
    state = encoder.state_dict()
    assert state["_extra_state"] == observation_schema()
    stream = BytesIO()
    torch.save(state, stream)
    stream.seek(0)
    J2AsyncDAROMEncoder().load_state_dict(torch.load(stream, weights_only=True))

    legacy = GaussianActor(obs_dim=139, nav_dim=2, actor_leader_features=True)
    legacy.load_state_dict(legacy.state_dict(), strict=True)
    assert legacy(torch.zeros(1, 139), deterministic=True)[0].shape == (1, 2)
    with pytest.raises(ValueError, match="version and layout"):
        encoder.load_state_dict(legacy.encoder.state_dict(), strict=False)
    for key in ("version", "actor", "critic"):
        state["_extra_state"] = {**observation_schema(), key: None}
        with pytest.raises(ValueError, match="version and layout"):
            encoder.load_state_dict(state)
    with pytest.raises(ValueError, match="version and layout"):
        torch.nn.Sequential(encoder).load_state_dict({}, strict=False)
