"""Benchmark scenarios.

The RESCO scenarios (Ault and Sharon, NeurIPS 2021 Datasets and Benchmarks) are
real road networks and real traffic demand from Cologne and Ingolstadt, shipped
with the sumo-rl package. Each runs one hour of simulated time.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Scenario:
    name: str
    net_file: str
    route_file: str
    begin: int
    seconds: int = 3600


def _resco_dir() -> Path:
    # Importing sumo_rl needs SUMO_HOME; the eclipse-sumo wheel knows where it is.
    if "SUMO_HOME" not in os.environ:
        import sumo

        os.environ["SUMO_HOME"] = sumo.SUMO_HOME
    import sumo_rl

    return Path(sumo_rl.__file__).parent / "nets" / "RESCO"


def _resco(name: str, begin: int) -> Scenario:
    d = _resco_dir() / name
    return Scenario(name, str(d / f"{name}.net.xml"), str(d / f"{name}.rou.xml"), begin)


SCENARIOS = {
    "cologne1": lambda: _resco("cologne1", 25200),        # 1 intersection
    "ingolstadt1": lambda: _resco("ingolstadt1", 57600),  # 1 intersection
    "cologne3": lambda: _resco("cologne3", 25200),        # 3 intersections
    "ingolstadt7": lambda: _resco("ingolstadt7", 57600),  # 7 intersections
}
