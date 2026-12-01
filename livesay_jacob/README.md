# Claim Verification and Contradiction-Feedback Debate — Final Model

Team: Error404  
Course: CS 3368 — Introduction to Artificial Intelligence  
Team member: Jacob Livesay

## Project Overview

This project evaluates whether claim extraction, contradiction detection, and question-grounded verification improve multi-agent debate accuracy on GSM8K mathematical reasoning problems.

The final model extends the interim contradiction-feedback model by checking individual solutions against the original mathematical problem before the agents revise their answers.

## Final Model Improvements

- Checks for omitted quantities.
- Identifies potential unit and rate mismatches.
- Checks for double-counted quantities.
- Flags potential arithmetic errors.
- Validates supporting quotations against the original question and agent responses.
- Performs verification even when both agents agree.
- Supplies targeted verification feedback before each revision.
- Preserves the original five-round debate structure without increasing the number of model calls.

The verification system identifies potential errors using the language model. Python validates the supporting quotations and response structure, but does not independently prove mathematical correctness.

The correct dataset answers are used for evaluation only.

## Experimental Configuration

| Setting | Value |
|---|---|
| Language model | Qwen2.5-3B-Instruct |
| Dataset | GSM8K |
| Number of agents | 2 |
| Debate rounds | 5 |
| Question batch size | 4 |
| Precision | Float16 |
| Maximum generation tokens | 512 |
| Completed pilot sample | 25 questions |
| Planned final sample | 200 questions |
| Evaluation hardware | Google Colab Tesla T4 |

## Project Files

- `claim_verification.py` — Final claim verification and contradiction-feedback model.
- `test_claim_verification.py` — Six additional verification unit tests.
- `contradiction_debate.py` — Original interim model.
- `test_contradiction_debate.py` — Interim model unit tests.
- `runner.py` — Shared experiment runner.
- `test_runner.py` — Shared runner unit tests.
- `question_ids.json` — Shared GSM8K question IDs.
- `requirements.txt` — Required Python dependencies.
- `colab_contradiction.ipynb` — Original Google Colab notebook.
- `SHARED_RUNNER_README.md` — Shared runner documentation.

## Installation

Python 3.10–3.12 is recommended. A compatible NVIDIA GPU or Google Colab GPU runtime is recommended for model execution.

From the folder containing `runner.py`, install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the unit tests:

```bash
python -m unittest -v
```

All 16 unit tests passed in both the local development environment and Google Colab.

## Running the Final Model

Four-question smoke test:

```bash
python -u claim_verification.py --limit 4 --question-batch-size 4 --output results/verification-smoke
```

25-question pilot experiment:

```bash
python -u claim_verification.py --limit 25 --question-batch-size 4 --output results/verification-pilot
```

200-question evaluation:

```bash
python -u claim_verification.py --limit 200 --question-batch-size 4 --output results/verification-final
```

Experiments can be resumed using the same command, configuration, and output directory. Use a separate output directory when changing experimental settings.

When running in Google Colab, select a GPU runtime and save the output directory to Google Drive to preserve completed batches between sessions.

## Experimental Results

The interim and final models were evaluated using the same 25 GSM8K question IDs.

| Metric | Interim Model | Final Model |
|---|---:|---:|
| Questions evaluated | 25 | 25 |
| Single-agent accuracy | 84% | 84% |
| Debate accuracy | 84% | 88% |
| Correct debate answers | 21 | 22 |
| Incorrect agreement rate | 16% | 8% |
| Unresolved rate | 0% | 4% |
| Final answer parsing failure rate | 0% | 4% |
| Total model calls | 425 | 425 |
| Evaluation time | 23.0 minutes | 38.9 minutes |
| Unit tests passed | 10 | 16 |

The final model improved pilot accuracy by four percentage points and reduced incorrect agreements by 50% relative to the interim model without increasing the number of model calls.

The final model required additional execution time and produced one unresolved answer.

The McNemar exact test comparing the final model against the single-agent baseline returned a p-value of 1.0. The observed improvement is preliminary and is not statistically significant.

## Saved Experimental Results

- `contradiction-pilot-v1/` — Original 25-question interim evaluation.
- `claim-verification-smoke-v1/` — Completed four-question verification test.
- `claim-verification-pilot-v1/` — Completed 25-question final model evaluation.
- `claim-verification-final-v1/` — Partial results from the planned 200-question evaluation.

Completed experiments contain summary statistics and saved batch results. The experiment configuration is retained in `run.json`.

## Limitations

- The completed evaluation contains only 25 questions.
- The pilot questions informed model development and do not constitute an independent holdout evaluation.
- The planned 200-question experiment was interrupted by Google Colab GPU usage limits.
- Verification candidates generated by the language model may be incorrect.
- Quotation validation does not guarantee semantic or mathematical correctness.
- Analysis outputs are not separately persisted by the shared runner.
- The final model requires more execution time than the interim model.

## Future Improvements

- Complete the planned 200-question evaluation.
- Evaluate performance on an independent holdout sample.
- Add deterministic arithmetic verification.
- Improve final answer formatting and parsing.
- Save and analyze individual verification candidates.
- Reduce execution time without sacrificing accuracy.

## Sources and Acknowledgments

- Shared runner, question IDs, requirements, and runner tests: Cannon Thomas, TeamError404 project repository. Original shared files retained.
- A. Williams, N. Nangia, and S. R. Bowman, "A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference," NAACL-HLT, 2018, pp. 1112–1122. DOI: 10.18653/v1/N18-1101. Inspiration for entailment, contradiction, and neutral claim relationships.
- Qwen model card: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct
- GSM8K dataset: https://huggingface.co/datasets/openai/gsm8k

Related verification research is documented in the final project PowerPoint. The model does not use a trained MultiNLI classifier or MultiNLI fine-tuning.

## Repository

https://github.com/CannonThomas/TeamError404
