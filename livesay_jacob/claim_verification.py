"""Draft source-grounded verification variant for the shared GSM8K runner."""
import json

from contradiction_debate import analysis_prompt, normalize, parse_pairs, revision_prompts
from runner import ROUNDS, main

KINDS = {"omitted_quantity", "unit_mismatch", "double_count", "arithmetic", "other"}


def verification_prompt(question, previous):
    """Request both cross-agent comparisons and independent source checks."""
    base = analysis_prompt(question, previous)
    # Keep the original problem and prior solutions, replacing its JSON instructions.
    context = base.split("\n\nProblem:", 1)[1]
    return (
        "Audit two mathematical solutions against the original problem, even if "
        "the agents agree. Extract up to two verbatim cross-agent claim pairs "
        "and label each entailment, contradiction, or neutral. Do not choose a winner. "
        "Independently check each solution for missing relevant quantities, incorrect "
        "units or rates, double counting, arithmetic errors and misread conditions. "
        "For each possible issue, quote an exact relevant phrase from the question "
        "and an exact phrase from the affected solution. Explain what needs checking; "
        "do not invent quantities or use an external answer. Return only JSON. "
        "Use empty lists when no issue is found. At most four checks. Format:\n"
        '{"pairs":[{"claim_a":"exact quote","claim_b":"exact quote",'
        '"relation":"contradiction","reason":"explanation"}],'
        '"checks":[{"agent":"A","kind":"omitted_quantity",'
        '"question_quote":"exact quote","solution_quote":"exact quote",'
        '"reason":"explanation"}]}\n'
        "Allowed kinds: omitted_quantity, unit_mismatch, double_count, arithmetic, other."
        "\n\nProblem:" + context
    )


def parse_checks(response, question, previous):
    """Validate evidence spans; this does not prove the proposed issue is true."""
    start, end = response.find("{"), response.rfind("}")
    if start < 0 or end < start:
        return []
    try:
        data = json.loads(response[start:end + 1])
    except (ValueError, TypeError):
        return []
    if not isinstance(data, dict) or not isinstance(data.get("checks"), list):
        return []
    checks = []
    for check in data["checks"][:4]:
        if not isinstance(check, dict) or not all(isinstance(check.get(k), str) for k in
                ("agent", "kind", "question_quote", "solution_quote", "reason")):
            continue
        agent = check["agent"].strip().upper()
        kind = check["kind"].strip().lower()
        q = check["question_quote"].strip()
        s = check["solution_quote"].strip()
        reason = check["reason"].strip()
        if agent not in {"A", "B"} or kind not in KINDS or not q or not s or not reason:
            continue
        if normalize(q) not in normalize(question) or normalize(s) not in normalize(previous["AB".index(agent)]):
            continue
        checks.append(dict(agent=agent, kind=kind, question_quote=q, solution_quote=s, reason=reason))
    return checks


def verification_revision_prompts(question, previous, response):
    """Preserve contradiction feedback and add source-grounded audit candidates."""
    pairs = parse_pairs(response, previous)
    checks = parse_checks(response, question, previous)
    prompts = revision_prompts(question, previous, pairs)
    feedback = "\n".join(
        f'- Solver {c["agent"]} ({c["kind"]}): Problem says "{c["question_quote"]}"; '
        f'solution says "{c["solution_quote"]}". Check: {c["reason"]}'
        for c in checks
    ) or "No validated source-check candidate was returned; this is not proof of correctness."
    audit = ("\n\nSource-verification candidates (may be wrong):\n" + feedback +
             "\nIndependently check every relevant quantity, unit, rate and participant "
             "against the problem. Check for missing or repeated quantities and recompute. "
             "Do not accept an audit candidate without verifying it. End with FINAL: <number>.")
    return [p + audit for p in prompts]


def verification_steps(question, initial):
    turns = [initial]
    for _ in range(ROUNDS):
        prior = turns[-1]
        analysis, = yield [verification_prompt(question, prior)]
        replies = yield verification_revision_prompts(question, prior, analysis)
        turns.append(replies)
    return turns


if __name__ == "__main__":
    main(steps=verification_steps, variant="claim-verification-v2-draft")
