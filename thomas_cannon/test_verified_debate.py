import unittest

import runner
from verified_debate import verified_steps


class VerifiedDebateTests(unittest.TestCase):
    def test_five_rounds_keep_batched_calls_and_shared_initial_baseline(self):
        calls = []

        def generate(prompts):
            calls.append(prompts)
            return ["FINAL: 2" if "Problem: A" in p else "FINAL: 3" for p in prompts]

        rows = runner.evaluate_group([("A", "2"), ("B", "3")], generate, verified_steps)
        self.assertEqual([len(p) for p in calls], [4] * 6)
        self.assertEqual(sum(r["unique_model_completions"] for r in rows), 24)
        for row in rows:
            self.assertEqual(len(row["debate_responses"]), 6)
            self.assertEqual(row["baseline_response"], row["debate_responses"][0][0])
            self.assertTrue(row["debate_correct"])
        for exchange in calls[1:]:
            self.assertTrue(all("Recompute" in p and "100 words" in p for p in exchange))
        self.assertEqual(calls[0], [p for q in ("A", "B") for p in runner.initial_prompts(q)])

    def test_both_agents_read_only_previous_round(self):
        steps = verified_steps("Compute", ["FIRST_A", "FIRST_B"])
        first = next(steps)
        self.assertIn("Your prior solution:\nFIRST_A", first[0])
        self.assertIn("Other solver's prior solution:\nFIRST_B", first[0])
        second = steps.send(["SECOND_A", "SECOND_B"])
        self.assertIn("Your prior solution:\nSECOND_B", second[1])
        self.assertIn("Other solver's prior solution:\nSECOND_A", second[1])
        self.assertNotIn("FIRST_A", second[0])


if __name__ == "__main__":
    unittest.main()
