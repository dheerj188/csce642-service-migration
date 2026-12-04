# When Does Planning Pay Off? Sequential Service Migration in Vehicular Edge Networks

CSCE 642: Deep Reinforcement Learning, Texas A&M University, Fall 2026. Course project.

Dheemanth Joshi and Vikas Somayajula

- **Report:** [`report/main.pdf`](report/main.pdf)
- **Video:** *(YouTube link to be added)*

## Summary

In our undergraduate capstone, a DDPG agent allocated bandwidth and compute and migrated services in a vehicular
edge network, and a simple proportional rule beat it. This project shows why and then fixes the setting:

1. **Diagnosis.** The capstone benchmark replayed every state variable from a file, so the action never reached
   the next state and the problem was a contextual bandit. There, a myopic agent (γ = 0) wins: 597 against 507.
2. **Closed loop.** In a new corridor environment, service placement and the compute backlog carry over between
   slots. The result reverses. TD3 with γ = 0.98 that chooses only the migrations, with a rule splitting the
   resources, beats the best rule by +31.1 [27.4, 35.0] and a per-slot oracle by +12.4 [7.8, 17.2] on 100 test
   episodes. Fewer vehicles miss their delay limit: 18.8% against 21.2% for the best rule.
3. **Extension.** On a 2D street grid, plain TD3 fails. Anchoring TD3 to a policy written by an LLM recovers a
   gain of +12.6 over the rule.

## Layout

| Path | Contents |
|---|---|
| `python/mec/` | Environments (`closed_loop.py` corridor, `grid.py` 2D grid, `env.py` capstone open loop), agents (`td3.py`, `ddpg.py`, `sac.py`, `ppo.py`, `dqn.py`), baselines and per-slot oracle (`baselines.py`), hybrid control (`hybrid.py`) |
| `python/tests/` | 92 unit tests (`pytest`) |
| `python/results/` | Saved per-episode results behind every table and figure; `results/figures/neurips/` holds the report's figures |
| `python/README.md` | Detailed documentation of the environments, the design choices and the calibration |
| `report/` | The report (`main.tex`, NeurIPS style) and its PDF; `main_ieee.tex` is an older IEEE-format version |
| `Code/time_series_data/` | The capstone's open-loop time series, used only by the diagnosis (Section 3) |

## Setup

```sh
cd python
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest          # 92 tests, about 1 minute
```

Everything runs on a laptop CPU. No GPU is needed.

## Reproducing the results

All commands run from `python/`. Trained models (`runs/`) are not in the repository. The training scripts
recreate them, and the evaluation scripts write the JSON files in `results/` that the tables and figures use.

| Report | Command |
|---|---|
| Table 1, the open-loop diagnosis | `.venv/bin/python diagnose_open_loop.py` |
| Rule and oracle baselines (Tables 5, 6) | `.venv/bin/python eval_baselines.py --sweep c_mig 0.2 0.5 1` |
| All RL runs: 10 seeds, 7 settings (about 450 runs) | `.venv/bin/python run_proposal_experiments.py` |
| RL against the rules, every setting (Table 5, Figure 5) | `.venv/bin/python proposal_tables.py` |
| Headline, 100 test episodes (Table 6) | `.venv/bin/python eval_100.py` |
| Migration timing (Table 7, Figure 4) | `.venv/bin/python analyse_behaviour.py` |
| Service-level metrics (Table 8) | `.venv/bin/python eval_metrics.py` |
| Generalization across settings | `.venv/bin/python generalise.py` |
| RL migrations with the oracle's split (Table 9) | `.venv/bin/python rl_plus_oracle.py` |
| 2D grid extension (Figure 7) | `.venv/bin/python grid_tables.py`, `.venv/bin/python llm_search.py` (needs Anthropic API credentials) |
| All figures | `.venv/bin/python make_figures.py --style neurips` |

A single TD3 run takes about 6 minutes:
`.venv/bin/python train_td3.py --help`.

## Credits

- **Capstone.** The system model, the radio and utility models, the open-loop time series and the original
  Julia DDPG and DQN come from our capstone: G. Bolar, D. Joshi, S. P. Chennamsetti and V. K. Tumuluru, "DRL
  based service migration and resource allocation in vehicular edge networks," AIIoT 2024.
  Its code is at [dheerj188/Mobile_Edge_Computing](https://github.com/dheerj188/Mobile_Edge_Computing).
  The Python code here includes a port of it, which is tested against the Julia original.
- **Libraries.** PyTorch, NumPy, SciPy, Gymnasium, pycma, Matplotlib, pytest, and the Anthropic Python SDK
  for the LLM extension. No RL library code is used.
- **AI use.** We used Claude (Anthropic), through Claude Code, to write most of the new code, run the
  experiments, and draft the figures and the report, under our direction. Claude is also part of the method of
  the grid extension. See the AI Usage Statement in the report.
