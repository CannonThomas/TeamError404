# Joseph Nguenang: Base + proposer/critic roles and early stop

## Status

Implementation prepared. The proposer/critic variant is ready for a pilot run.
Experimental results have not yet been collected.

## Setup
1. Open a terminal in this folder and install the required packages:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Make sure `runner.py`, `question_ids.json`, `requirements.txt`, and
   `proposer_critic_early_stop.py` are all present in this same folder.
   A CUDA-compatible GPU is recommended for faster model generation.

## How to run

Run a 25-question pilot from inside this folder:

```bash
python proposer_critic_early_stop.py --limit 25 --question-batch-size 4 --output results/pilot
```

The script uses the shared runner and its pinned Qwen2.5-3B-Instruct model
and GSM8K test-set revisions. It saves checkpoints and a `summary.json`
file in `results/pilot/`.

To run the full set of question IDs in `question_ids.json`, omit `--limit`
or set it to the number of IDs in that file. Use a different output folder
for a separate experiment configuration.

## Files
| File | What it does |
|---|---|
| `proposer_critic_early_stop.py` | Joseph's variant: the critic checks the proposer's solution and gives an independent numeric answer; the proposer then revises. The debate stops early when both parsed numeric answers agree. |
| `runner.py` | Shared experiment runner: loads the model and GSM8K data, runs the baseline and debate, scores answers, and saves checkpoints and summary metrics. |
| `question_ids.json` | Fixed GSM8K test-question IDs used for the team's paired comparison. |
| `requirements.txt` | Python package dependencies needed to run the experiment. |
| `README.md` | Setup, run instructions, file descriptions, and results for this variant. |
| `results/pilot/` | Output directory created by the pilot run, including checkpoints, `run.json`, and `summary.json`. |

## Results
| Model | Accuracy (%) | Model calls |
|---|---:|---:|
| Single agent (baseline) | Pending experiment | Pending experiment |
| This model | Pending experiment | Pending experiment |
| Model from paper | Not measured in this project | Not reported |

Run from inside this folder. Use relative paths only; no paths to your own computer.
