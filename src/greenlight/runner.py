"""Run one simulated hour and measure what drivers experience."""

from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from .scenarios import SCENARIOS

# Signal timing rules shared by every controller, baseline or learned, so results are comparable.
DELTA_TIME = 5   # seconds between decisions
YELLOW_TIME = 3
MIN_GREEN = 5
MAX_GREEN = 60   # passed to sumo-rl, which (as of 1.4.5) does not enforce it


@dataclass
class EpisodeResult:
    scenario: str
    controller: str
    seed: int
    trips: int
    mean_delay_s: float        # time lost compared with driving at full speed (RESCO's main metric)
    mean_travel_time_s: float
    mean_waiting_s: float      # time spent stopped


def read_tripinfo(path: str) -> tuple[int, float, float, float]:
    root = ET.parse(path).getroot()
    trips = root.findall("tripinfo")
    if not trips:
        return 0, 0.0, 0.0, 0.0
    n = len(trips)
    delay = sum(float(t.get("timeLoss")) for t in trips) / n
    duration = sum(float(t.get("duration")) for t in trips) / n
    waiting = sum(float(t.get("waitingTime")) for t in trips) / n
    return n, delay, duration, waiting


def tripinfo_cmd(path: str) -> str:
    """SUMO options that record every trip, including ones still on the road when the hour ends."""
    return f"--tripinfo-output {path} --tripinfo-output.write-unfinished"


def make_sumo_env(
    scenario_name: str,
    seed: int = 0,
    delta_time: int = DELTA_TIME,
    seconds: int | None = None,
    fixed_ts: bool = False,
    single_agent: bool = False,
    reward_fn="diff-waiting-time",
    tripinfo: str | None = None,
):
    """Build a sumo-rl environment for a scenario with Greenlight's standard settings."""
    scenario = SCENARIOS[scenario_name]()
    from sumo_rl import SumoEnvironment  # SUMO_HOME is set by SCENARIOS

    return SumoEnvironment(
        net_file=scenario.net_file,
        route_file=scenario.route_file,
        begin_time=scenario.begin,
        num_seconds=seconds or scenario.seconds,
        delta_time=delta_time,
        yellow_time=YELLOW_TIME,
        min_green=MIN_GREEN,
        max_green=MAX_GREEN,
        single_agent=single_agent,
        reward_fn=reward_fn,
        fixed_ts=fixed_ts,
        sumo_seed=seed,
        use_gui=False,
        sumo_warnings=False,
        additional_sumo_cmd=tripinfo_cmd(tripinfo) if tripinfo else None,
    )


def run_episode(scenario_name: str, controller, seed: int = 0, delta_time: int = DELTA_TIME, seconds: int | None = None) -> EpisodeResult:
    with tempfile.TemporaryDirectory() as tmp:
        tripinfo = os.path.join(tmp, "tripinfo.xml")
        env = make_sumo_env(
            scenario_name,
            seed=seed,
            delta_time=delta_time,
            seconds=seconds,
            fixed_ts=controller.uses_fixed_program,
            tripinfo=tripinfo,
        )
        try:
            env.reset()
            done = {"__all__": False}
            while not done["__all__"]:
                _obs, _rew, done, _info = env.step(controller.act(env))
        finally:
            env.close()
        trips, delay, duration, waiting = read_tripinfo(tripinfo)
    return EpisodeResult(scenario_name, controller.name, seed, trips, delay, duration, waiting)
