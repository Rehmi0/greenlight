# Roadmap

One issue per day, each closed by a pull request.

## Week 2: first learning agent (single intersection)
1. Wrap a single RESCO intersection as a Gymnasium environment for training. Done: `greenlight.envs.SignalEnv`.
2. Train a DQN agent (Stable-Baselines3) on cologne1 with the queue-length reward.
3. Evaluate the trained agent with the same runner and seeds as the baselines.
4. Try two other rewards (waiting-time change, pressure) and compare.
5. Train on ingolstadt1, where max-pressure did worse than fixed timing.
6. Learning curves: plot delay against training steps.
7. Save and load trained models; add an `RLController` that plugs into `run_episode`.

## Week 3: many intersections
8. Run baselines on cologne3 and ingolstadt7.
9. Independent agents, one per intersection, sharing one network.
10. Add neighbours' queues to each agent's observation and measure the effect.
11. Robustness: train on one hour of demand, test on demand scaled up 20%.
12. Compare with the numbers published in the RESCO paper, noting any setting differences.

## Week 4: results and write-up
13. Final results table across all scenarios and seeds.
14. Ablation: which observation features matter most.
15. Side-by-side SUMO GUI recording, fixed timing vs the agent, as a GIF.
16. Write-up and v1.0 release.
