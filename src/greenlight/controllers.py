"""Signal controllers. Every controller picks, for each traffic light, which green phase comes next."""

from __future__ import annotations


class FixedTime:
    """The timing plan that came with the city network. The baseline every method must beat."""

    name = "fixed_time"
    uses_fixed_program = True

    def act(self, env) -> dict:
        return {}


class MaxPressure:
    """Max-pressure control (Varaiya, 2013): give green to the movement set whose
    incoming lanes hold the most vehicles relative to their outgoing lanes.
    A strong, well-studied rule that learning methods are expected to beat."""

    name = "max_pressure"
    uses_fixed_program = False

    def act(self, env) -> dict:
        actions = {}
        for ts_id, ts in env.traffic_signals.items():
            links = ts.sumo.trafficlight.getControlledLinks(ts_id)
            lane_count = ts.sumo.lane.getLastStepVehicleNumber
            best_phase, best_pressure = 0, float("-inf")
            for i, phase in enumerate(ts.green_phases):
                pressure = 0
                for signal_index, state in enumerate(phase.state):
                    if state in "Gg" and signal_index < len(links):
                        for in_lane, out_lane, _via in links[signal_index]:
                            pressure += lane_count(in_lane) - lane_count(out_lane)
                if pressure > best_pressure:
                    best_phase, best_pressure = i, pressure
            actions[ts_id] = best_phase
        return actions
