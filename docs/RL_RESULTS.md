# RL Agent: Method and Results

**AI assistance:** the RL agent, training and evaluation changes were implemented with Claude Code. This goes beyond the AI use stated in the proposal and must be disclosed in the final report.

## Method
- **Network:** scores each (state, legal option) pair: 195 state + 63 option features, 192 hidden units. Only legal options are scored, which is equivalent to invalid-action masking.
- **Multi-card choices:** picked one at a time, with a STOP action once the minimum is met.
- **Learning:** double DQN, 5-step returns, gamma 0.995, replay 150k, 24,000 games per run. Trained from random weights.
- **Opponents:** random early on, then heuristic plus frozen past snapshots (self-play).
- **Sparse reward:** +1 win, -1 loss.
- **Shaped reward:** sparse plus `gamma*phi(s') - phi(s)`, with `phi = 0.1*(prize lead) + 0.1*(net damage on board)/350`. Potential-based, so the optimal policy is unchanged (Ng et al., 1999).

## Tournament (34 best-of-3 per pair, 204 matches, official cabt environment)
| Row vs column | Random | Heuristic | Search | RL |
|---|---|---|---|---|
| Random | - | 0.00 | 0.03 | 0.03 |
| Heuristic | 1.00 | - | 0.82 | 0.53 |
| Search | 0.97 | 0.18 | - | 0.18 |
| RL | 0.97 | 0.47 | 0.82 | - |

| Agent | Series win % | Avg turns | Avg steps | Avg prize diff | ms/move |
|---|---|---|---|---|---|
| Random | 2.0 | 8.7 | 46.3 | -0.44 | 0.016 |
| Heuristic | 78.4 | 8.6 | 55.0 | 0.12 | 0.090 |
| Search | 44.1 | 7.3 | 41.6 | 0.21 | 22.129 |
| RL | 75.5 | 7.9 | 47.8 | 0.07 | 0.282 |

RL and Heuristic are statistically tied: 47% of 34 series has a 95% interval of roughly 31-63%.

## Reward-shaping ablation (3 seeds each, final checkpoints, 1,000 fresh games)
| Reward | vs Heuristic by seed | Mean | vs Random mean |
|---|---|---|---|
| Shaped | 0.520, 0.491, 0.500 | 0.504 | 0.935 |
| Sparse | 0.503, 0.507, 0.479 | 0.496 | 0.924 |

No detectable difference: the 0.8-point gap is within noise (about +/-3 points per 1,000-game estimate). Curves: `evaluation/rl_ablation.png`.

## Limitations
- The deployed model (shaped, seed 0, final) was chosen as the highest of 12 checkpoints on the 1,000-game test, so its 52.0% there is optimistic. The tournament games are fresh.
- Checkpoints saved as "best" by the 300-game training evaluation did worse than final ones in all 6 runs against the heuristic (by 0.3 to 7 points), so final checkpoints are used.
- The engine's shuffles and coin flips are not seeded; seeds control only the learner.
- All games are mirror matches with one deck. The agent may not transfer to other Kaggle decks.
- Option features include hand-coded expected damage, so this is not learning from raw observations alone.
