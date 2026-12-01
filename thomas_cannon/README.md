# Cannon Thomas — Arithmetic-audit debate

## Final-model change

The final variant recomputes quantities and arithmetic at each of five
simultaneous exchanges. It asks the agents to justify answer changes and
limits revision explanations to 100 words. This instruction belongs to each
ordinary exchange. It is a prompt-level improvement to evaluate experimentally.
It does not execute arithmetic or guarantee correct reasoning.

The initial prompts and reused single-agent baseline match the interim.
Qwen2.5-3B-Instruct and GSM8K use the pinned revisions in runner.py. Ordered
question IDs, float16 precision, groups of four, greedy decoding and the
512-token cap match the interim. Each condition uses 12 completions per
question, including the reused baseline, and all five rounds. A 25-question
run uses 300 completions in 42 batches. A 200-question run uses 2,400
completions in 300 batches per condition.

## Run

Use Python 3.10–3.12. Select a free Colab T4 GPU. Extract the handoff ZIP,
open colab_final.ipynb in Colab and run its cells. Upload the complete handoff
ZIP when prompted. Results save on Google Drive. Approve Drive permission
in the browser.

From this folder, run these terminal commands in order.

    python -m pip install -r requirements.txt
    python -m unittest -v
    python -u runner.py --limit 25 --output results/base-25
    python -u verified_debate.py --limit 25 --output results/audit-25
    python compare_results.py results/base-25 results/audit-25 --output results/comparison-25.json

The final submission reports 25 development questions. This replaces the
original 200-question evaluation because of compute and team timing.
Set output folders on Drive in Colab. Rerun an identical command to
resume. Use one process per output folder. run.json pins source hashes and
settings. runtime.json records GPU and actual precision for resumed sessions.
Keep both files with results. Model and data download without a paid API.

## Evaluation

results/pilot-batch4 contains the archived interim pilot. Both methods scored
84% on 25 questions, with four wrong agreements and zero final unresolved
answers. These are interim results. The final variant completed the same 25-question development pilot.
With the revised parser applied to both saved conditions, the final variant
scored 88% versus 84% for interim debate. Evaluation took 650.87 seconds
versus 1123.59 seconds (42.1% less), with 300 completions in each condition.
Wrong agreement decreased from 16% to 8%, with one unresolved disagreement
(4%). Both final-round parse failure rates were zero after rescoring.
The paired protocol McNemar p-value was 1.0. This pilot is exploratory.

The first parser scored the final variant at 76%. Inspection found three
unreadable final answers with explicit FINAL or END markers. rescore_results.py
applies the same generalized marker parser to both conditions without new
generation. Original raw transcripts and summaries are preserved. Separate
rescored folders include scoring.json with the parser hash and source run.
The 200-question run was stopped and its partial checkpoints are excluded.
There is no held-out performance claim.

Run both current conditions in the same GPU environment. compare_results.py
checks ordered questions, model/data revisions, precision, token limit and
batch size. It requires complete checkpoints and matching initial baseline
answers. Investigate a baseline mismatch before reporting a gain. It reports
correct-to-wrong regressions and recoveries. Summary files separate parse
failure from final disagreement and retain exact paired McNemar testing.
Unresolved final disagreements count as incorrect.

These same 25 questions informed protocol and parser development. Results
are exploratory and have no independent holdout validation. The paired
accuracy difference is one question and is not statistically significant.

## Files

- runner.py — shared evaluator and interim exchange protocol.
- verified_debate.py — arithmetic-audit revision protocol.
- compare_results.py — matched comparison and regression counts.
- rescore_results.py — reanalysis of saved transcripts with parser provenance.
- colab_final.ipynb — upload, Drive checkpoints and visible progress.
- question_ids.json — the team's ordered 200 test IDs.
- test_*.py — protocol, scoring, checkpoint and comparison tests.
- results/pilot-batch4 — archived interim manifest and answer transcripts.

## Sources

Dhuliawala et al., Chain-of-Verification Reduces Hallucination in Large
Language Models, Findings of ACL 2024, pp. 3563–3578,
DOI 10.18653/v1/2024.findings-acl.212. Independent verification inspires the
prompt. CoVe uses separate verification stages and other benchmarks.

Huang et al., Large Language Models Cannot Self-Correct Reasoning Yet,
ICLR 2024. The paper motivates tracking answer regressions and controlling
inference cost.
https://proceedings.iclr.cc/paper_files/paper/2024/file/8b4add8b0aa8749d80a34ca5d941c355-Paper-Conference.pdf

Retain the existing Liang, Qwen and GSM8K citations in the merged deck.
Confirm that these two new papers do not overlap teammates' references.
Reference metrics: CoVe has 113 citations in a cached Scopus-generated
Elsevier profile; Huang has 1,729 citations in OpenAlex (checked Dec 1, 2026).
The Huang slide identifies Scopus venue coverage, rather than claiming an
individually verified Scopus record. See REFERENCE_CHECKS.txt for sources,
cache dates and the scope of each indexing claim.

## Final submission packaging

Error404_final_model_v1.zip contains exactly the team PPTX and
Error404_software_v1.zip. The software ZIP contains ordinary member folders,
including thomas_cannon, with each member's standalone code/data and README.
The handoff ZIP transfers Cannon's work to the team.
