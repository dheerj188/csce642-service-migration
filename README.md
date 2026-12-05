# When Does Planning Pay Off? Sequential Service Migration in Vehicular Edge Networks

CSCE 642: Deep Reinforcement Learning, Texas A&M University, Fall 2026. Course project.

Dheemanth Joshi and Vikas Somayajula

- **Report:** [`report/main.pdf`](report/main.pdf)
- **Slides:** [`slides/slides.pdf`](slides/slides.pdf) (10-slide talk); [`slides/slides_detailed.pdf`](slides/slides_detailed.pdf) (full 29-slide version)
- **Video:** [https://www.youtube.com/watch?v=PxYCT-6EQic](https://www.youtube.com/watch?v=PxYCT-6EQic) (7-minute version; the full presentation is in the same playlist)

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

```
mec/        the Python package: environments, agents, baselines, oracle
scripts/    training, evaluation and figure scripts (run from the repository root)
tests/      92 unit tests
results/    saved per-episode results behind every table and figure
runs/       the trained models (actor.pt) and training histories behind every table
data/       the capstone's open-loop time series
docs/       detailed documentation
report/     the report (LaTeX and PDF)
slides/     the presentation (Beamer and PDF)
```

| Path | Contents |
|---|---|
| `mec/` | Environments (`closed_loop.py` corridor, `grid.py` 2D grid, `env.py` capstone open loop), agents (`td3.py`, `ddpg.py`, `sac.py`, `ppo.py`, `dqn.py`), rule baselines and the per-slot oracle (`baselines.py`), hybrid control (`hybrid.py`), LLM-written policies (`llm_policy.py`) |
| `scripts/` | One script per experiment (table below) and `train_td3.py`, the trainer for TD3, DDPG, SAC and PPO |
| `tests/` | 92 unit tests (`pytest`), including parity with the capstone's Julia code |
| `results/` | Saved results; `results/figures/neurips/` holds the report's figures |
| `runs/` | Trained models (`actor.pt`) and training histories (`history.json`) of every run in the report, about 170 MB |
| `data/time_series_data/` | The capstone's open-loop time series, used only by the diagnosis (Section 3 of the report) |
| `docs/details.md` | Detailed documentation of the environments, the design choices and the calibration |
| `report/` | The report (`main.tex`, NeurIPS style) and its PDF; `main_ieee.tex` is an older IEEE-format version |

## Setup

```sh
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # also installs the mec package
.venv/bin/python -m pytest                                              # 92 tests, about 1-2 minutes
```

`requirements.txt` pins the exact package versions used for every experiment, with Python 3.12. Everything runs
on a laptop CPU. No GPU is needed.

## Reproducing the results

All commands run from the repository root. The trained models of every run are included in `runs/`, so the
evaluation scripts (tables, behavior, service metrics, generalization, figures) reproduce the report's numbers
directly, in minutes, without retraining. They write the JSON files in `results/` that the tables and figures use.

The training scripts skip any run whose `runs/.../history.json` already exists. To retrain from scratch, move
`runs/` aside first; all corridor runs take about 9-14 hours on a laptop with 5 parallel workers.

| Report | Command |
|---|---|
| Table 1, the open-loop diagnosis | `.venv/bin/python scripts/diagnose_open_loop.py` |
| Rule and oracle baselines (Tables 7, 8) | `.venv/bin/python scripts/eval_baselines.py --sweep c_mig 0.2 0.5 1` |
| All RL runs: 10 seeds, 7 settings (about 450 runs) | `.venv/bin/python scripts/run_proposal_experiments.py` |
| RL against the rules, every setting (Table 7, Figure 5) | `.venv/bin/python scripts/proposal_tables.py` |
| Headline, 100 test episodes (Table 8) | `.venv/bin/python scripts/eval_100.py` |
| Migration timing (Table 9, Figure 4) | `.venv/bin/python scripts/analyse_behaviour.py` |
| Service-level metrics (Table 10) | `.venv/bin/python scripts/eval_metrics.py` |
| Generalization across settings | `.venv/bin/python scripts/generalise.py` |
| RL migrations with the oracle's split (Table 11) | `.venv/bin/python scripts/rl_plus_oracle.py` |
| 2D grid extension (Figure 7) | `.venv/bin/python scripts/grid_tables.py`, `.venv/bin/python scripts/llm_search.py` (needs Anthropic API credentials) |
| All figures | `.venv/bin/python scripts/make_figures.py --style neurips` |

A single TD3 run takes about 6 minutes:
`.venv/bin/python scripts/train_td3.py --help`.

**The LLM parts and API keys.** No API key is stored in this repository. Only the LLM searches themselves
(`scripts/llm_search.py`, `scripts/llm_reward_search.py`) call the Anthropic API; they read `ANTHROPIC_API_KEY`
from the environment, and each search cost under $1. Everything else runs without a key:

- every prompt, response and candidate policy of our searches is saved in `results/llm/`, and the final
  policies are in `runs/llm_rl/anchor_llm.py` (LLM-written) and `runs/llm_rl/anchor_rule.py` (the rule);
- `sh scripts/run_llm_rl_pipeline.sh` trains the LLM-anchored TD3 runs from these saved policies; it calls the
  API only if `runs/llm_rl/reward_search/best_potential.py` is missing, and that file is included;
- `scripts/llm_search.py --dry-run` runs the whole search loop with random proposals and no API calls.

## Credits

- **Capstone.** The system model, the radio and utility models, the open-loop time series and the original
  Julia DDPG and DQN come from our capstone: G. Bolar, D. Joshi, S. P. Chennamsetti and V. K. Tumuluru, "DRL
  based service migration and resource allocation in vehicular edge networks," AIIoT 2024.
  Its code is at [dheerj188/Mobile_Edge_Computing](https://github.com/dheerj188/Mobile_Edge_Computing).
  The code here includes a Python port of it (`mec/env.py`, `mec/ddpg.py`, `mec/dqn.py`), which is tested against the Julia original.
- **Libraries.** PyTorch, NumPy, SciPy, Gymnasium, pycma, Matplotlib, pytest, and the Anthropic Python SDK
  for the LLM extension. No RL library code is used.
- **AI use.** Claude (Anthropic), through Claude Code, wrote the new code and ran the experiments, under our
  direction. We also used it to restructure and rephrase the report. Claude is also part of the method of
  the grid extension. See the AI Usage Statement in the report.
