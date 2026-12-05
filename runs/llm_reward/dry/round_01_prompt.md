## Results so far (score = true discounted return of the trained policy on the validation episodes)
| id | round | idea | score | per seed | vs no shaping | curve (episode 0 -> end) | migrations/slot | forced/slot | remote/slot | backlog | violation rate | shaping mean / std / mean abs (true r per step) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no_shaping | 0 | plain TD3 (Phi = 0) | 1100.1 | 1082, 1119 | +0.0 | 1251 -> 1251 -> 1100 | 7.16 | 1.46 | 10.9 | 0.0 | 0.241 | - |

## Code of the best 4 potentials

Propose 2 new potentials. Make them different from each other and from what has been tried: refine the best, and also test at least one different idea.