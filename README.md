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

## How it works

- `greenlight.scenarios`: the RESCO networks (bundled with sumo-rl) and their one-hour demand windows.
- `greenlight.controllers`: `FixedTime` (the city's own plan) and `MaxPressure` (Varaiya, 2013).
- `greenlight.runner.run_episode`: runs one hour in SUMO and reads every finished trip to report delay, travel time and waiting time.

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
