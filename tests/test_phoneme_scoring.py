import unittest

from data_tools.l2arctic_annotations import ARPABET_39
from eval.fu2021_metrics import paper_counts
from eval.phoneme_scoring import align_canonical, detection_counts, ipa_to_arpabet, masked_per_counts


class PhonemeScoringTest(unittest.TestCase):
    def test_ipa_mapping_retains_multi_phone_and_unknown_outputs(self):
        self.assertEqual(ipa_to_arpabet("ɑːɹ"), ("AA", "R"))
        self.assertEqual(ipa_to_arpabet("ɚ"), ("ER",))
        self.assertEqual(ipa_to_arpabet("ʔ"), ("OOV",))
        self.assertEqual(ipa_to_arpabet("<pad>"), ())
        self.assertIn(ipa_to_arpabet("ɾ")[0], ARPABET_39)

    def test_edits_have_expected_positions_and_gap_anchors(self):
        operations = align_canonical(["K", "AE", "T", "D"], ["G", "AE", "T", "W", "D"])
        self.assertEqual([(edit["type"], edit["position"]) for edit in operations], [
            ("substitution", 0), ("correct", 1), ("correct", 2), ("addition", 3), ("correct", 3),
        ])
        deleted = align_canonical(["K", "AE", "T"], ["K", "T"])
        self.assertEqual(deleted[1]["type"], "deletion")
        self.assertEqual(deleted[1]["position"], 1)

    def test_unk_counts_as_a_gold_error_and_gap_counting_is_one_to_one(self):
        gold = [
            {"position": 0, "type": "substitution", "perceived": "UNK"},
            {"position": 1, "type": "addition"},
            {"position": 1, "type": "addition"},
        ]
        predicted = [{"position": 0, "type": "deletion"}, {"position": 1, "type": "addition"}]
        self.assertEqual(detection_counts(gold, predicted), (2, 0, 1))
        self.assertEqual(detection_counts(gold, [{"position": 0, "type": "addition"}]), (0, 1, 3))

    def test_masked_per_unk_absorbs_at_most_one_token(self):
        reference = ["K", "UNK", "T"]
        self.assertEqual(masked_per_counts(reference, ["K", "G", "T"]), (0, 2))
        self.assertEqual(masked_per_counts(reference, ["K", "T"]), (0, 2))
        self.assertEqual(masked_per_counts(reference, ["K", "V", "G", "T"]), (1, 2))
        self.assertEqual(masked_per_counts(reference, ["B", "G", "T"]), (1, 2))

    def test_fu_recipe_skips_unpaired_hypothesis_insertions(self):
        counts = paper_counts(["K", "T"], ["K", "T"], ["K", "AH", "T"])
        self.assertEqual((counts["ta"], counts["fp"]), (2, 0))

    def test_fu_recipe_counts_err_detection_independently_of_diagnosis(self):
        counts = paper_counts(["K", "T"], ["err", "T"], ["G", "T"])
        self.assertEqual((counts["tp"], counts["diagnosis_error"], counts["fn"]), (1, 1, 0))
