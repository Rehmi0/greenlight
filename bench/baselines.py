"""Run the baselines on the RESCO scenarios and write a results table.

    python bench/baselines.py --scenarios cologne1 ingolstadt1 --seeds 3
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from greenlight import FixedTime, MaxPressure, run_episode  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="+", default=["cologne1", "ingolstadt1"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--markdown", default="results/baselines.md")
    args = parser.parse_args()

    rows = []
    for scenario in args.scenarios:
        for controller in (FixedTime(), MaxPressure()):
            results = [run_episode(scenario, controller, seed) for seed in range(args.seeds)]
            delays = [r.mean_delay_s for r in results]
            row = {
                "scenario": scenario,
                "controller": controller.name,
                "delay": statistics.mean(delays),
                "delay_sd": statistics.stdev(delays) if len(delays) > 1 else 0.0,
                "travel": statistics.mean(r.mean_travel_time_s for r in results),
                "waiting": statistics.mean(r.mean_waiting_s for r in results),
                "trips": statistics.mean(r.trips for r in results),
            }
            rows.append(row)
            print(row, flush=True)

    lines = [
        "# Baselines on RESCO scenarios",
        "",
        f"One simulated hour per run, {args.seeds} seeds, mean ± standard deviation. Lower is better.",
        "",
        "| Scenario | Controller | Mean delay (s) | Mean travel time (s) | Mean waiting (s) | Trips |",
        "|---|---|---|---|---|---|",
        *[
            f"| {r['scenario']} | {r['controller']} | {r['delay']:.1f} ± {r['delay_sd']:.1f} | {r['travel']:.1f} | {r['waiting']:.1f} | {r['trips']:.0f} |"
            for r in rows
        ],
    ]
    Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
    Path(args.markdown).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
