import unittest

from src.legacy_head_selection import eligible_token_rows, select_legacy_heads


def record(pieces):
    return {"example_id": "1", "patching_results": {"token_level": [
        {"step": i, "token_id": i, "token_str": piece, "pos_tag": "NN",
         "hm_matrix": [[0.9, 0.8]] if i == 0 else
                      [[0.1, 0.4]] if i == 1 else [[0.01, 0.95]]}
        for i, piece in enumerate(pieces)
    ]}}


class LegacySelectionTests(unittest.TestCase):
    def test_filters_prompt_and_complete_trigger(self):
        rec = record(["prompt", "reason", "The", "answer", "is"])
        rows, boundary = eligible_token_rows(rec, "The answer is")
        self.assertEqual([r["step"] for r in rows], [1])
        self.assertEqual(boundary, "complete_trigger")
        for metric, expected in (("jsd", 0), ("margin", 1)):
            result = select_legacy_heads(rec, "The answer is", metric, 1)
            selected = result["patching_results"]["final_multi_head"]["selected_heads"]
            self.assertEqual((selected[0]["head"], selected[0]["step"]), (expected, 1))
            self.assertNotIn("metrics", result)

    def test_incomplete_trigger_tail(self):
        rec = record(["prompt", "reason", "The", "answer"])
        rows, boundary = eligible_token_rows(rec, "The answer is")
        self.assertEqual([r["step"] for r in rows], [1])
        self.assertEqual(boundary, "saved_trigger_prefix")

    def test_missing_or_noncontiguous_boundary_fails(self):
        for rec in (record(["prompt", "reason"]), record(["prompt", "The"])):
            with self.assertRaises(ValueError):
                eligible_token_rows(rec, "The answer is")
        rec = record(["prompt", "reason", "The", "answer", "is"])
        rec["patching_results"]["token_level"][1]["step"] = 4
        with self.assertRaises(ValueError):
            eligible_token_rows(rec, "The answer is")


if __name__ == "__main__":
    unittest.main()
