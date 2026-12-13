"""Run with python -m pytest. Only the initial Menagerie download uses the network."""
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import numpy as np
import pytest

from envs import Go2Env, G1Env, H1Env
from envs.menagerie import _ensure_file
from scripts.vnrobo_callback import VnRoboCallback


@pytest.mark.parametrize("factory,size", [(Go2Env, 12), (G1Env, 13), (H1Env, 11)])
def test_policy_coordinates_and_dynamics(factory, size):
    env = factory()
    try:
        obs, _ = env.reset(seed=4)
        assert env.observation_space.contains(obs)
        assert env.action_space.shape == (size,)
        assert env._model.geom("floor").type[0] == mujoco.mjtGeom.mjGEOM_PLANE
        np.testing.assert_allclose(obs[:size], env._get_default_pose()[7:])
        for i, name in enumerate(env._get_joint_names()):
            joint = env._model.joint(name)
            assert env._qpos[i] == joint.qposadr[0]
            assert env._qvel[i] == joint.dofadr[0]
            assert env._model.actuator_trnid[env._policy_motors[i], 0] == joint.id
        action = np.zeros(size, dtype=np.float32)
        action[0] = 0.1
        obs, reward, _, _, _ = env.step(action)
        assert env._data.time == pytest.approx(1 / env.control_freq)
        assert env.observation_space.contains(obs) and np.isfinite(reward)
        assert np.all(np.abs(env._data.ctrl) <= np.max(np.abs(env._model.actuator_ctrlrange), axis=1))
        if factory is G1Env:
            assert env._data.ctrl[env._policy_motors[0]] == pytest.approx(env._get_default_pose()[7] + 0.05)
        else:
            assert env._data.ctrl[env._policy_motors[0]] != 0
        np.testing.assert_allclose(env.reset()[0][:size], env._get_default_pose()[7:])
    finally:
        env.close()


def test_bad_download_cannot_replace_file(tmp_path):
    path = tmp_path / "mesh"
    path.write_bytes(b"old")
    with patch("envs.menagerie.urlopen", return_value=BytesIO(b"truncated")):
        with pytest.raises(ValueError, match="checksum"):
            _ensure_file(path, "https://example.invalid/mesh", "0" * 64)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"old"


def test_monitor_throttles_by_time_even_after_failed_receipt(capsys):
    agent = Mock()
    agent.send_heartbeat.side_effect = [False, True]
    callback = VnRoboCallback(agent, "go2")
    callback.model = SimpleNamespace(ep_info_buffer=[])
    with patch("scripts.vnrobo_callback.time") as clock:
        clock.monotonic.return_value = 1
        callback.num_timesteps = 3
        assert callback._on_step()
        agent.send_heartbeat.assert_called_once_with(status="online", payload={"step": 3, "simulation": "go2"})
        output = capsys.readouterr()
        assert not output.out and "not confirmed" in output.err
        clock.monotonic.return_value = 60
        assert callback._on_step() and agent.send_heartbeat.call_count == 1
        clock.monotonic.return_value = 61
        callback.model.ep_info_buffer = [{"r": 2}, {"r": 5}]
        callback.num_timesteps = 10002
        assert callback._on_step()
        agent.send_heartbeat.assert_called_with(
            status="online", payload={"simulation": "go2", "step": 10002, "mean_reward": 3.5}
        )
        assert "confirmed training step 10002" in capsys.readouterr().out


def test_legacy_key_rejected_without_echo(capsys):
    from scripts.train import parse_args

    with patch("sys.argv", ["train.py", "--monitor", "--vnrobo-key", "fixture-only"]):
        with pytest.raises(SystemExit) as error:
            parse_args()
    assert error.value.code == 2
    assert "fixture-only" not in capsys.readouterr().err


def test_optional_sdk_must_support_device_tokens():
    from scripts.vnrobo_callback import fleet_agent

    with patch.dict("sys.modules", {"vnrobo_agent": SimpleNamespace(__version__="0.1.0")}):
        with pytest.raises(SystemExit, match="verified"):
            fleet_agent()
