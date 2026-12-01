import json
import unittest
from claim_verification import parse_checks, verification_prompt, verification_revision_prompts, verification_steps
from runner import evaluate_group


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.question = "There are 10 yellow pens and 22 green pens. How many pens?"
        self.prior = ["22 green pens. FINAL: 22", "22 green pens. FINAL: 22"]
        self.check = dict(agent="A", kind="omitted_quantity", question_quote="10 yellow pens",
                          solution_quote="22 green pens", reason="Check whether yellow pens were counted.")

    def response(self, check):
        return json.dumps(dict(pairs=[], checks=[check]))

    def test_same_answer_still_checked(self):
        response = self.response(self.check)
        self.assertEqual(parse_checks(response, self.question, self.prior), [self.check])
        for p in verification_revision_prompts(self.question, self.prior, response):
            self.assertIn("10 yellow pens", p)
            self.assertIn("Check whether yellow pens were counted.", p)
        self.assertIn("even if the agents agree", verification_prompt(self.question, self.prior))

    def test_ungrounded_question_quote_rejected(self):
        self.assertEqual(parse_checks(self.response(dict(self.check, question_quote="99 red pens")), self.question, self.prior), [])

    def test_ungrounded_solution_quote_rejected(self):
        self.assertEqual(parse_checks(self.response(dict(self.check, solution_quote="FINAL: 99")), self.question, self.prior), [])

    def test_wrong_agent_rejected(self):
        self.assertEqual(parse_checks(self.response(dict(self.check, agent="B")), self.question, [self.prior[0], "FINAL: 32"]), [])

    def test_malformed_analysis_safe(self):
        self.assertEqual(parse_checks("invalid", self.question, self.prior), [])
        self.assertIn("not proof of correctness", verification_revision_prompts(self.question, self.prior, "invalid")[0])

    def test_shared_runner_integration(self):
        def fake_generate(prompts):
            return ['{"pairs":[],"checks":[]}'] if len(prompts) == 1 else ["FINAL: 32"] * len(prompts)
        result, = evaluate_group([(self.question, "32")], fake_generate, steps=verification_steps)
        self.assertEqual(result["debate_calls"], 17)
        self.assertTrue(result["debate_correct"])


if __name__ == "__main__":
    unittest.main()
