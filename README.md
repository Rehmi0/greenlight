# Greenlight

**Teaching traffic lights to think, and proving it on real city traffic.**

Most traffic signals run a fixed timing plan written years ago. Greenlight trains reinforcement learning agents to time signals from live queue information, and measures them against strong baselines on real road networks and real traffic demand from Cologne and Ingolstadt, using the [RESCO benchmark](https://github.com/Pi-Star-Lab/RESCO) (Ault and Sharon, NeurIPS 2021) and the [SUMO](https://eclipse.dev/sumo/) traffic simulator.

## Results so far: baselines

One simulated hour, 3 seeds. Delay is the time a driver loses compared with driving at full speed. Lower is better. Full table: [results/baselines.md](results/baselines.md).

| Intersection | Fixed timing plan | Max-pressure |
|---|---|---|
| Cologne (1 intersection) | 38.5 s | **20.9 s** |
| Ingolstadt (1 intersection) | **26.8 s** | 32.7 s |

Already an interesting finding: max-pressure, a well-known rule that gives green to the busiest approach, halves delay in Cologne but makes Ingolstadt worse. Neither rule wins everywhere, which is the gap a learning agent has to close.

The RL agent comes in week 2. The target is to beat the better of the two baselines on every scenario.

## Training environment

`greenlight.envs.SignalEnv` wraps one intersection as a [Gymnasium](https://gymnasium.farama.org/) environment, ready for Stable-Baselines3 or any other RL library. Every 5 simulated seconds the agent sees each incoming lane's density and queue plus the current phase, and picks the next green phase. It uses the same timing rules, demand and seeds as the baselines, and reports delay the same way: a test checks that driving it with max-pressure reproduces the runner's result exactly.

```python
from greenlight.envs import SignalEnv

env = SignalEnv("cologne1", reward="queue")
obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, terminated, done, info = env.step(env.action_space.sample())
print(info["episode_result"].mean_delay_s)
```

Where a learning agent starts from, on Cologne, seed 0, one hour (21 observation values, 4 green phases):

| Policy | Mean delay |
|---|---|
| Always the same phase | 404.8 s |
| Random phase every 5 s | 133.7 s |
| Max-pressure | 20.9 s |

## How it works

- `greenlight.scenarios`: the RESCO networks (bundled with sumo-rl) and their one-hour demand windows.
- `greenlight.controllers`: `FixedTime` (the city's own plan) and `MaxPressure` (Varaiya, 2013).
- `greenlight.runner.run_episode`: runs one hour in SUMO and reads every finished trip to report delay, travel time and waiting time.
- `greenlight.envs.SignalEnv`: one intersection as a Gymnasium environment for training.

```python
from greenlight import MaxPressure, run_episode
print(run_episode("cologne1", MaxPressure(), seed=0))
```

## Reproduce

```bash
pip install -e ".[dev]"
python bench/baselines.py --scenarios cologne1 ingolstadt1 --seeds 3
pytest
```

SUMO comes from the `eclipse-sumo` package, so there is nothing else to install.

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## License

MIT. Road networks and demand come from RESCO via sumo-rl.
