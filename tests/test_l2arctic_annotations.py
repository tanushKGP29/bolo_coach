import unittest

from data_tools.l2arctic_annotations import ARPABET_39, map_phone, parse_phones


def grid(*labels: str, boundaries=None) -> str:
    times = boundaries if boundaries is not None else range(len(labels) + 1)
    rows = [
        'File type = "ooTextFile"', 'Object class = "TextGrid"',
        'item [1]:', '    name = "phones"', f"    intervals: size = {len(labels)}",
    ]
    for index, label in enumerate(labels, start=1):
        rows.extend([
            f"    intervals [{index}]:", f"        xmin = {times[index - 1]}",
            f"        xmax = {times[index]}", f'        text = "{label}"',
        ])
    # A second tier can repeat a phone error. It must not be read twice.
    rows.extend([
        'item [2]:', '    name = "Error"', '    intervals: size = 1',
        '    intervals [1]:', '        xmin = 0', '        xmax = 1', '        text = "K,G,s"',
    ])
    return "\n".join(rows)


class PhonesTest(unittest.TestCase):
    def test_timed_substitution_example_without_corpus_access(self):
        parsed = parse_phones(grid(
            "sil", "SH", "AE1", "L", "AY1", "K,G,s", "AE1", "R", "IY0", "Y", "UW1", "sil", "",
            boundaries=[0, 0.12, 0.32, 0.36, 0.43, 0.55, 0.67, 0.78, 0.86, 0.9, 1.01, 1.18, 1.34, 1.36],
        ))
        self.assertEqual(parsed.canonical, "SH AE L AY K AE R IY Y UW".split())
        self.assertEqual(parsed.perceived, "SH AE L AY G AE R IY Y UW".split())
        self.assertEqual(parsed.perceived_detailed, parsed.perceived)
        self.assertEqual(parsed.error_positions, [4])
        self.assertEqual(parsed.errors, [{
            "start_s": 0.55, "end_s": 0.67, "raw_label": "K,G,s", "type": "substitution",
            "canonical": "K", "perceived": "G", "perceived_variant": False,
        }])

    def test_addition_deletion_variant_and_silence(self):
        parsed = parse_phones(grid("", "sil", "sp", "spn", "AH0", "T,sil,d", "sil,AX,a", "R,R*,s"))
        self.assertEqual(parsed.canonical, ["AH", "T", "R"])
        self.assertEqual(parsed.perceived, ["AH", "AH", "R"])
        self.assertEqual(parsed.perceived_detailed, ["AH", "AH", "R*"])
        self.assertEqual([event["type"] for event in parsed.errors], ["deletion", "addition", "substitution"])
        self.assertEqual(parsed.error_positions, [1, 2, 2])
        self.assertIsNone(parsed.errors[0]["perceived"])
        self.assertIsNone(parsed.errors[1]["canonical"])
        self.assertTrue(parsed.errors[2]["perceived_variant"])
        self.assertEqual(parsed.issues, [])

    def test_unknown_phone_stays_unknown_and_bad_labels_are_logged(self):
        parsed = parse_phones(grid("V, err,s", "V,V8,s", "QQ", "K,G,d"))
        self.assertEqual(parsed.canonical, ["V", "V"])
        self.assertEqual(parsed.perceived, ["UNK", "V"])
        self.assertEqual(parsed.perceived_detailed, ["UNK", "V"])
        self.assertEqual(parsed.errors[0]["perceived"], "UNK")
        self.assertEqual([issue["fatal"] for issue in parsed.issues], [False, False, True, True])
        self.assertEqual(parsed.issues[2]["token"], "QQ")
        self.assertEqual(parsed.issues[3]["raw_label"], "K,G,d")
        self.assertEqual(len(set(ARPABET_39)), 39)
        self.assertEqual(map_phone("  AA*1").symbol, "AA")

    def test_unknown_addition_preserves_its_position(self):
        parsed = parse_phones(grid("K", "sil,err,a", "AH1,AA*1,s", "T"))
        self.assertEqual(parsed.canonical, ["K", "AH", "T"])
        self.assertEqual(parsed.perceived, ["K", "UNK", "AA", "T"])
        self.assertEqual(parsed.perceived_detailed, ["K", "UNK", "AA*", "T"])

    def test_forced_alignment_provides_only_canonical_phones(self):
        parsed = parse_phones(grid("sil", "AW1", "T", ""), manual=False)
        self.assertEqual(parsed.canonical, ["AW", "T"])
        self.assertEqual(parsed.perceived, [])
        self.assertEqual(parsed.perceived_detailed, [])
        self.assertEqual(parsed.errors, [])

    def test_incorrect_interval_count_is_rejected(self):
        broken = grid("AA1").replace("intervals: size = 1", "intervals: size = 3", 1)
        with self.assertRaisesRegex(ValueError, "interval count"):
            parse_phones(broken)
