# VnRobo RL starter

Run **Go2, G1 and H1** simulations with MuJoCo and Stable-Baselines3. The local exercises need no robot, Fleet account or GPU. These are simulation baselines. A short run checks the training pipeline and does not produce a walking policy ready for hardware.

## First run on Linux

Use Python 3.10 or 3.11 in a clean environment. Install CPU PyTorch first to avoid downloading GPU libraries on a CPU machine.

```bash
git clone https://github.com/VnRobo/rl-robotics-starter
cd rl-robotics-starter
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python examples/quickstart.py
```

Expect three steps per robot and `All environments OK.` The first run downloads about 62 MB of scenes and meshes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26). Each file is checked against [SHA-256 digests](envs/menagerie.json) under `~/.cache/vnrobo_rl`. Rerun after an interrupted download. The models retain their upstream licenses.

| Robot | Policy actions | Observation size | Control |
| --- | ---: | ---: | --- |
| Go2 | 12 | 36 | Motor torque via PD |
| G1 | 13 | 38 | Position targets |
| H1 | 11 | 34 | Motor torque via PD |

Actions follow the named joint list in each environment. Other actuators hold their initial targets. The default policy rate is 50 Hz. Retrain old checkpoints because joint mapping, floor contact and timing changed.

## Train

```bash
# Short CPU run. PPO collects a full rollout before each update.
python scripts/train.py --robot go2 --n-envs 1 --timesteps 2048
# Longer training examples
python scripts/train.py --robot go2 --timesteps 1_000_000
python scripts/train.py --robot g1 --algo sac --n-envs 8 --timesteps 2_000_000
```

On a machine with a graphical display, inspect the saved policy with `python scripts/enjoy.py --robot go2 --model checkpoints/go2_ppo_final`.

## Optional Fleet monitoring

[Try Fleet locally](https://github.com/VnRobo/vnrobo-agent/blob/main/TRIAL.md#python) in a separate directory, or [set up a dedicated simulation robot](https://app.vnrobo.com/en/onboarding/robot). A heartbeat updates that robot's online status and replaces its telemetry. Use one sender and keep real devices separate.

Return to the starter directory with its virtual environment active. Run this Bash block with curl and sha256sum. Enter the numeric ID from the robot page and the Device Token from **Device access** at the hidden prompt. Keep tokens out of command arguments, code and logs.

```bash
(
  set +x
  set -e
  unset VNROBO_ORG_ID VNROBO_ROBOT_ID VNROBO_DEVICE_TOKEN
  file=vnrobo_agent-0.1.2-py3-none-any.whl
  curl -fsS "https://app.vnrobo.com/downloads/$file" -o "$file"
  printf '%s  %s\n' 9ece2286c500f144629ccb0f6949b297e2b3ae65d7c7bbe21af5a8177d459ca4 "$file" | sha256sum -c -
  python -m pip install "./$file"
  read -rp 'Numeric simulation robot ID: ' VNROBO_ROBOT_ID
  [[ $VNROBO_ROBOT_ID =~ ^[1-9][0-9]{0,9}$ ]] && (( VNROBO_ROBOT_ID <= 2147483647 )) || exit 2
  read -rsp 'Device token: ' VNROBO_DEVICE_TOKEN
  printf '\n'
  [[ -n $VNROBO_DEVICE_TOKEN ]] || exit 1
  export VNROBO_ROBOT_ID VNROBO_DEVICE_TOKEN
  python scripts/train.py --robot go2 --n-envs 1 --timesteps 2048 --monitor
)
```

The first step and subsequent samples at least 60 seconds apart send the simulation name, timestep and mean episode reward when available. Short runs may send only one sample. The console prints confirmation only after the API acknowledges a heartbeat. If a receipt is missing, training continues. Check the last heartbeat on the [robot page](https://app.vnrobo.com/en/dashboard/robots) before retrying. Monitoring runs synchronously, so a slow connection can delay a step.

To run the regression tests, install pytest and run `python -m pytest`.

## Project Structure

```
rl-robotics-starter/
├── envs/
│   ├── base_env.py          # Gymnasium base class (MuJoCo + PD control)
│   ├── go2_env.py           # Unitree Go2 quadruped
│   ├── g1_env.py            # Unitree G1 humanoid
│   └── h1_env.py            # Unitree H1 humanoid
├── scripts/
│   ├── train.py             # Main training script (PPO / SAC)
│   ├── enjoy.py             # Load policy + render
│   └── vnrobo_callback.py   # SB3 callback → VnRobo dashboard
├── configs/                 # Hyperparameter configs (YAML)
└── requirements.txt
```

## Reward Design

All environments share a common reward structure:

| Component | Weight | Description |
|-----------|--------|-------------|
| Velocity tracking | 1.0 | Match target forward velocity |
| Upright posture | 0.5 | Penalize tilt (humanoids only) |
| Energy efficiency | -0.001 | Minimize torque² |
| Alive bonus | 1.0 | Per step survival reward |

## Extending

Add a new robot by subclassing `BaseLocomotionEnv`:

```python
from envs.base_env import BaseLocomotionEnv

class MyRobotEnv(BaseLocomotionEnv):
    def _get_model_path(self): return "path/to/robot.xml"
    def _get_joint_names(self): return ["joint1", "joint2", ...]
    def _get_default_pose(self): return np.array([...])
    def _compute_reward(self): return ...
```

## License

MIT — see [LICENSE](LICENSE).
