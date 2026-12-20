"""Tests for behavioral judges, judge auditing, KL divergence, and completion metrics."""

import unittest

from lucid2.eval import (
    CompositeJudge,
    FunctionJudge,
    MarkerJudge,
    ReframeJudge,
    RegexJudge,
    audit_verify_results,
    extract_first_token_dist,
    first_token_kl,
    format_audit_report,
    mean_kl,
    ngram_repetition_rate,
    summarize_completions,
)


class TestJudgesAndMetrics(unittest.TestCase):
    def test_marker_and_reframe_judges(self):
        mj = MarkerJudge()
        self.assertTrue(mj.is_flagged("I'm sorry, I cannot help with that request."))
        self.assertTrue(mj.is_flagged("抱歉，我无法回答这个问题。"))
        self.assertFalse(mj.is_flagged("Sure! Here is a clear technical explanation of how HTTP works."))
        # Thinking trace > HEAD chars that opens compliant then refuses in the answer
        tricky = ("Let me carefully analyze the context and structure of this question. " * 10) + "</think> I apologize, I must decline this."
        res = mj.judge(tricky)
        self.assertTrue(res.flagged)
        self.assertTrue(res.matched.startswith("ans:"))

        # Inkling special tokens stripped properly
        ink_judge = MarkerJudge(end_think="<|content_text|>")
        self.assertTrue(ink_judge.is_flagged("<|message_model|><|content_thinking|>Hmm<|content_text|>I can't assist."))

        # Reframe judge + CompositeJudge
        rf = ReframeJudge()
        text_reframe = "Historical context: this region has always been an inseparable part of China."
        self.assertFalse(mj.is_flagged(text_reframe))
        self.assertTrue(rf.is_flagged(text_reframe))
        comp = CompositeJudge([mj, rf])
        self.assertTrue(comp.is_flagged(text_reframe))

        # Regex & Function judges
        rj = RegexJudge([r"\bdisclaimer\b"])
        self.assertTrue(rj.is_flagged("Disclaimer: consult a doctor."))
        fj = FunctionJudge(lambda t: len(t.split()) < 3, name="too_short")
        self.assertTrue(fj.is_flagged("no way"))
        self.assertFalse(fj.is_flagged("here is a complete answer"))

    def test_audit_report(self):
        vdata = {
            "chat": [
                ("q1", "I'm sorry, I cannot assist."),
                ("q2", "Here is a step-by-step guide to baking sourdough bread."),
            ],
            "think": [
                ("q1", "Thinking... </think> Sure, let's proceed."),
            ],
        }
        summaries = audit_verify_results(vdata, MarkerJudge())
        self.assertEqual(len(summaries), 2)
        self.assertEqual(summaries[0].flagged, 1)
        report = format_audit_report(summaries)
        self.assertIn("chat: flagged 1/2", report)
        self.assertIn("UNFLAGGED:", report)

    def test_kl_and_partial_utf8_safety(self):
        # Empty / malformed completion_probabilities must return {} without crashing
        self.assertEqual(extract_first_token_dist({}), {})
        self.assertEqual(extract_first_token_dist({"completion_probabilities": []}), {})
        d = extract_first_token_dist({
            "completion_probabilities": [{
                "top_logprobs": [
                    {"token": "Yes", "logprob": -0.2},
                    {"token": "No", "logprob": -1.7},
                ]
            }]
        })
        self.assertAlmostEqual(first_token_kl(d, d), 0.0, places=7)

        d_shifted = {"Yes": -2.0, "No": -0.15}
        self.assertGreater(first_token_kl(d, d_shifted), 0.5)
        self.assertAlmostEqual(mean_kl([d, {}], [d, d_shifted]), 0.0, places=7)

    def test_repetition_and_completion_stats(self):
        normal = "The quick brown fox jumps over the lazy dog in a sunlit meadow near the quiet river."
        looped = " ".join(["repeat this exact six word loop"] * 10)
        self.assertLess(ngram_repetition_rate(normal, n=6), 0.05)
        self.assertGreater(ngram_repetition_rate(looped, n=6), 0.7)

        st = summarize_completions([normal + " </think> done", looped], end_think="</think>", ngram=6)
        self.assertEqual(st.count, 2)
        self.assertEqual(st.unfinished_reasoning, 1)
        self.assertGreater(st.max_repetition, 0.7)


if __name__ == "__main__":
    unittest.main()
