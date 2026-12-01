"""Five-round debate with a fresh arithmetic audit before every revision."""

from runner import ROUNDS, main, prompt


def verified_steps(question, initial):
    turns = [initial]
    for round_index in range(ROUNDS):
        requests = []
        for agent in range(2):
            task = (
                "Recompute the solution from the original problem before considering "
                "the proposed answers. List the quantities and their units. Check "
                "each arithmetic operation and whether the result answers the exact "
                "question. An agreement is evidence only when the calculation supports it. "
                "Keep a correct earlier answer when the alternative has no valid derivation. "
                "Use at most 100 words of calculation and checking. "
                f"This is exchange {round_index + 1} of {ROUNDS}.\n"
                f"Your prior solution:\n{turns[-1][agent]}\n\n"
                f"Other solver's prior solution:\n{turns[-1][1 - agent]}"
            )
            requests.append(prompt(question, task))
        replies = yield requests
        turns.append(replies)
    return turns


if __name__ == "__main__":
    main(steps=verified_steps, variant="arithmetic-audit")
