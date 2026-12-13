"""Opt-in telemetry for a dedicated Fleet simulation robot."""

import math
import sys
import time

from stable_baselines3.common.callbacks import BaseCallback


def fleet_agent():
    try:
        import vnrobo_agent
    except ImportError:
        raise SystemExit("Install the verified Fleet wheel from the README before using --monitor.")
    if getattr(vnrobo_agent, "__version__", None) != "0.1.2":
        raise SystemExit("Monitoring requires the verified vnrobo-agent 0.1.2 wheel.")
    try:
        return vnrobo_agent.VnRoboAgent()
    except ValueError as error:
        raise SystemExit(str(error)) from None


class VnRoboCallback(BaseCallback):
    """Report the first step and at most one sample per minute thereafter."""

    def __init__(self, agent, robot: str):
        super().__init__()
        self._agent = agent
        self._robot = robot
        self._next_send = 0.0

    def _on_step(self) -> bool:
        if time.monotonic() < self._next_send:
            return True
        episodes = self.model.ep_info_buffer
        payload = {"simulation": self._robot, "step": int(self.num_timesteps)}
        if episodes:
            reward = float(sum(ep["r"] for ep in episodes) / len(episodes))
            if math.isfinite(reward):
                payload["mean_reward"] = reward
        confirmed = self._agent.send_heartbeat(status="online", payload=payload)
        self._next_send = time.monotonic() + 60
        if confirmed:
            print(f"Fleet confirmed training step {self.num_timesteps}.")
        else:
            print("Fleet heartbeat not confirmed. Check the robot page. Training continues.", file=sys.stderr)
        return True
