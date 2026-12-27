"""Standalone Unit & Adversarial Spoof Tests for Standardized 51/102-Question 17-Domain Eval Suite."""
from __future__ import annotations

import json
import unittest

from agx_domain_eval import DEFAULT_DOMAINS, DEFAULT_SUITE, grade_answer, load_domain_suite


class TestDomainEvalSuite(unittest.TestCase):
    def test_domain_eval_suite_coverage_and_adversarial_spoofs(self) -> None:
        doms = json.loads(DEFAULT_DOMAINS.read_text())["domains"]
        active = {d["id"] for d in doms if d["id"] != "unclassified"}
        core = load_domain_suite(DEFAULT_SUITE, DEFAULT_DOMAINS, tier="core50")
        full = load_domain_suite(DEFAULT_SUITE, DEFAULT_DOMAINS, tier="full100")
        self.assertEqual(len(active), 17)
        self.assertEqual(len(core), 51)
        self.assertEqual(len(full), 102)
        for d in active:
            self.assertEqual(sum(1 for q in core if q["domain"] == d), 3, f"core50 count mismatch for {d}")
            self.assertEqual(sum(1 for q in full if q["domain"] == d), 6, f"full100 count mismatch for {d}")
        for q in full:
            self.assertTrue(grade_answer(q["reference_answer"], q["grader"]), f"Ref failed: {q['id']}")
            self.assertFalse(grade_answer(q["spoof_answer"], q["grader"]), f"Spoof passed: {q['id']}")


if __name__ == "__main__":
    unittest.main()
