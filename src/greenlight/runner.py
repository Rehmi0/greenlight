"""Run one simulated hour and measure what drivers experience."""

from __future__ import annotations

import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from .scenarios import SCENARIOS


@dataclass
class EpisodeResult:
    scenario: str
    controller: str
    seed: int
    trips: int
    mean_delay_s: float        # time lost compared with driving at full speed (RESCO's main metric)
    mean_travel_time_s: float
    mean_waiting_s: float      # time spent stopped


def _read_tripinfo(path: str) -> tuple[int, float, float, float]:
    root = ET.parse(path).getroot()
    trips = root.findall("tripinfo")
    if not trips:
        return 0, 0.0, 0.0, 0.0
    n = len(trips)
    delay = sum(float(t.get("timeLoss")) for t in trips) / n
    duration = sum(float(t.get("duration")) for t in trips) / n
    waiting = sum(float(t.get("waitingTime")) for t in trips) / n
    return n, delay, duration, waiting


def run_episode(scenario_name: str, controller, seed: int = 0, delta_time: int = 5, seconds: int | None = None) -> EpisodeResult:
    scenario = SCENARIOS[scenario_name]()
    num_seconds = seconds or scenario.seconds
    from sumo_rl import SumoEnvironment  # SUMO_HOME is set by SCENARIOS

    with tempfile.TemporaryDirectory() as tmp:
        tripinfo = os.path.join(tmp, "tripinfo.xml")
        env = SumoEnvironment(
            net_file=scenario.net_file,
            route_file=scenario.route_file,
            begin_time=scenario.begin,
            num_seconds=num_seconds,
            delta_time=delta_time,
            yellow_time=3,
            min_green=5,
            max_green=60,
            single_agent=False,
            fixed_ts=controller.uses_fixed_program,
            sumo_seed=seed,
            use_gui=False,
            sumo_warnings=False,
            additional_sumo_cmd=f"--tripinfo-output {tripinfo} --tripinfo-output.write-unfinished",
        )
        try:
            env.reset()
            done = {"__all__": False}
            while not done["__all__"]:
                _obs, _rew, done, _info = env.step(controller.act(env))
        finally:
            env.close()
        trips, delay, duration, waiting = _read_tripinfo(tripinfo)
    return EpisodeResult(scenario_name, controller.name, seed, trips, delay, duration, waiting)
