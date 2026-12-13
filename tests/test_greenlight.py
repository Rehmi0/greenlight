from types import SimpleNamespace

from greenlight import FixedTime, MaxPressure, run_episode


class FakeSumo:
    def __init__(self, links, counts):
        self.trafficlight = SimpleNamespace(getControlledLinks=lambda _id: links)
        self.lane = SimpleNamespace(getLastStepVehicleNumber=lambda lane: counts.get(lane, 0))


def make_env(counts):
    # Two signal indices: 0 = north->south, 1 = east->west.
    links = [[("n_in", "s_out", "")], [("e_in", "w_out", "")]]
    phases = [SimpleNamespace(state="Gr"), SimpleNamespace(state="rG")]
    ts = SimpleNamespace(sumo=FakeSumo(links, counts), green_phases=phases)
    return SimpleNamespace(traffic_signals={"tl1": ts})


def test_max_pressure_serves_the_busier_approach():
    assert MaxPressure().act(make_env({"n_in": 9, "e_in": 2})) == {"tl1": 0}
    assert MaxPressure().act(make_env({"n_in": 1, "e_in": 7})) == {"tl1": 1}


def test_max_pressure_counts_blocked_exits():
    # North has more cars, but its exit is jammed, so east-west moves more traffic.
    assert MaxPressure().act(make_env({"n_in": 9, "s_out": 9, "e_in": 4})) == {"tl1": 1}


def test_fixed_time_sends_no_actions():
    assert FixedTime().act(None) == {}


def test_short_simulation_runs():
    result = run_episode("cologne1", MaxPressure(), seed=0, seconds=300)
    assert result.trips > 0
    assert result.mean_delay_s >= 0
