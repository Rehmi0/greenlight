"""A single intersection as a Gymnasium environment, for training learning agents.

Every decision point (every 5 simulated seconds) the agent sees the intersection
and picks which green phase comes next. Timing rules, demand and seeds are the
same ones the baselines use, and at the end of each episode the environment
reports delay exactly as `run_episode` does, so trained agents and baselines
are measured on equal terms.

    from greenlight.envs import SignalEnv
    env = SignalEnv("cologne1")
    obs, info = env.reset(seed=0)
"""

from __future__ import annotations

import os
import tempfile

import gymnasium as gym

from .runner import DELTA_TIME, EpisodeResult, make_sumo_env, read_tripinfo, tripinfo_cmd

# Rewards built into sumo-rl. "queue" is minus the number of stopped vehicles on the incoming lanes.
REWARDS = ("queue", "diff-waiting-time", "pressure", "average-speed")


class SignalEnv(gym.Env):
    """One RESCO intersection controlled by one agent.

    Observation (values in [0, 1]): one-hot current green phase, whether the
    minimum green time has passed, then the density and the queue of each
    incoming lane.

    Action: index of the green phase to show next. If it differs from the
    current one, SUMO shows yellow first. A switch requested before the 5 s
    minimum green has passed is ignored. There is no maximum green: an agent
    that never switches starves the other approaches, and its delay shows it.

    Episode: one simulated hour (or `seconds`). It never terminates early; it is
    truncated at the end of the hour, and that step's info carries
    `episode_result`, an `EpisodeResult` with delay, travel time and waiting time.

    Seeds: `reset(seed=s)` runs SUMO with seed `s`, the same traffic as
    `run_episode(..., seed=s)`. `reset()` with no seed draws a new SUMO seed from
    the environment's random generator, so training sees varied but reproducible traffic.
    """

    metadata = {"render_modes": []}

    def __init__(self, scenario: str = "cologne1", reward: str = "queue", delta_time: int = DELTA_TIME, seconds: int | None = None):
        if reward not in REWARDS:
            raise ValueError(f"unknown reward {reward!r}, choose from {REWARDS}")
        self.scenario = scenario
        self.reward = reward
        self._tmp = tempfile.TemporaryDirectory(prefix="greenlight-")
        self._episode = 0
        self._tripinfo: str | None = None
        self._sumo_seed: int | None = None
        self.sumo_env = make_sumo_env(scenario, delta_time=delta_time, seconds=seconds, single_agent=True, reward_fn=reward)
        if len(self.sumo_env.ts_ids) != 1:
            self.close()
            raise ValueError(f"{scenario} has {len(self.sumo_env.ts_ids)} traffic lights; SignalEnv controls exactly one")
        self.ts_id = self.sumo_env.ts_ids[0]
        self.observation_space = self.sumo_env.observation_space
        self.action_space = self.sumo_env.action_space

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._sumo_seed = seed if seed is not None else int(self.np_random.integers(2**31 - 1))
        self._episode += 1
        self._tripinfo = os.path.join(self._tmp.name, f"tripinfo_{self._episode}.xml")
        self.sumo_env.additional_sumo_cmd = tripinfo_cmd(self._tripinfo)
        obs, info = self.sumo_env.reset(seed=self._sumo_seed)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.sumo_env.step(int(action))
        if truncated:
            self.sumo_env.close()  # SUMO writes the remaining trips when it closes
            trips, delay, duration, waiting = read_tripinfo(self._tripinfo)
            info["episode_result"] = EpisodeResult(self.scenario, "agent", self._sumo_seed, trips, delay, duration, waiting)
        return obs, float(reward), terminated, truncated, info

    def close(self):
        self.sumo_env.close()
        self._tmp.cleanup()
