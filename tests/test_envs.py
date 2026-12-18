import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from greenlight import MaxPressure, run_episode
from greenlight.envs import SignalEnv


@pytest.fixture
def env():
    e = SignalEnv("cologne1", seconds=300)
    yield e
    e.close()


def test_passes_gymnasium_checks(env):
    check_env(env, skip_render_check=True)


def test_spaces_match_the_intersection(env):
    ts = env.sumo_env.traffic_signals[env.ts_id]
    assert env.action_space.n == ts.num_green_phases
    assert env.observation_space.shape == (ts.num_green_phases + 1 + 2 * len(ts.lanes),)


def test_same_seed_same_traffic(env):
    def rollout(seed):
        obs, _ = env.reset(seed=seed)
        trace = [obs]
        for t in range(20):
            obs, *_ = env.step(t % env.action_space.n)
            trace.append(obs)
        return np.array(trace)

    np.testing.assert_array_equal(rollout(3), rollout(3))


def test_queue_reward_counts_stopped_cars(env):
    env.reset(seed=0)
    for _ in range(20):
        _obs, reward, *_ = env.step(0)
    assert reward == -env.sumo_env.traffic_signals[env.ts_id].get_total_queued()


def test_agrees_with_the_runner(env):
    """Driving the env with max-pressure must give exactly the runner's max-pressure result."""
    obs, _ = env.reset(seed=0)
    controller, truncated, steps = MaxPressure(), False, 0
    while not truncated:
        action = controller.act(env.sumo_env)[env.ts_id]
        obs, _reward, terminated, truncated, info = env.step(action)
        assert not terminated
        steps += 1
    assert steps == 300 // 5
    from_env = info["episode_result"]
    from_runner = run_episode("cologne1", MaxPressure(), seed=0, seconds=300)
    assert from_env.trips == from_runner.trips > 0
    assert from_env.mean_delay_s == from_runner.mean_delay_s
    assert from_env.mean_waiting_s == from_runner.mean_waiting_s


def test_rejects_multi_intersection_scenarios():
    with pytest.raises(ValueError, match="exactly one"):
        SignalEnv("cologne3")
