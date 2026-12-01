"""Proposer-critic debate with agreement-based early stopping for GSM8K."""

from runner import ROUNDS, final_answer, main, prompt


def proposer_critic_steps(question, initial):
    """Run up to ROUNDS critique/revision cycles, stopping on numeric agreement.

    Agent A is the proposer. Agent B is the critic. The critic must both
    identify issues in the proposal and state its independently checked answer.
    The proposer then responds to that critique with a revised solution.
    """
    turns = [initial]
    proposer_solution, critic_solution = initial

    for _ in range(ROUNDS):
        critique_prompt = prompt(
            question,
            "You are the CRITIC. Examine the PROPOSER's solution carefully. "
            "Check every important calculation against the original problem. "
            "Identify any specific error or explain why the reasoning is sound. "
            "Then solve the problem independently and state your own numeric "
            "answer on a separate FINAL: line. Do not simply agree with the proposer.\n\n"
            f"PROPOSER'S SOLUTION:\n{proposer_solution}\n\n"
            f"YOUR PREVIOUS CRITIQUE / SOLUTION:\n{critic_solution}"
        )
        critique, = yield [critique_prompt]

        revision_prompt = prompt(
            question,
            "You are the PROPOSER. Review the critic's feedback and independently "
            "recheck the original problem. Correct your solution if the critique "
            "reveals an actual error; otherwise explain why your original method "
            "is valid. Do not accept criticism automatically.\n\n"
            f"YOUR PREVIOUS SOLUTION:\n{proposer_solution}\n\n"
            f"CRITIC'S FEEDBACK AND INDEPENDENT ANSWER:\n{critique}"
        )
        revised, = yield [revision_prompt]

        # The transcript always contains two answer-bearing responses:
        # the proposer's revised solution and the critic's independent solution.
        pair = [revised, critique]
        turns.append(pair)
        proposer_solution, critic_solution = pair

        proposer_answer = final_answer(proposer_solution)
        critic_answer = final_answer(critic_solution)

        # Stop only when both responses contain parseable, identical answers.
        if proposer_answer is not None and proposer_answer == critic_answer:
            break

    return turns


if __name__ == "__main__":
    main(steps=proposer_critic_steps, variant="proposer-critic-early-stop-v1")
