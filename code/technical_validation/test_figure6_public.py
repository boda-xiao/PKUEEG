"""Figure 6 table-contract tests. Run with unittest; no EEG recordings required."""
import csv
import hashlib
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from figure6.analyze import load_public_tables


BH = ("participant_id", "session_id", "total_questions", "correct_answers", "comprehension_accuracy")
METRIC = "fisher_mean_pooled_channel_r"
NH = ("subject", "day", METRIC, "arithmetic_mean_pooled_channel_r")


def example_tables():
    behavior, neural = [], []
    for d in range(1, 4):
        for s in range(1, 26):
            sid, day = f"sub-{s:02d}", f"day{d}"
            correct = s + d
            behavior.append(dict(zip(BH, (sid, f"ses-{day}", 50, correct, correct / 50))))
            neural.append(dict(zip(NH, (sid, day, (s - 10 * d) / 100, 0.9))))
    return behavior, neural


def write_table(path, delimiter, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=header, delimiter=delimiter, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


class PublicFigure6TableTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.b = Path(tmp.name) / "pkueeg_comprehension_accuracy.tsv"
        self.n = Path(tmp.name) / "subject_day_summary.csv"

    def load(self, behavior, neural, bh=BH, nh=NH):
        write_table(self.b, "\t", bh, behavior)
        write_table(self.n, ",", nh, neural)
        return load_public_tables(self.b, self.n)

    def test_joins_by_id_in_stable_day_order_and_uses_the_fisher_metric(self):
        behavior, neural = example_tables()
        random.Random(15).shuffle(behavior)
        random.Random(34).shuffle(neural)
        pairs, hashes = self.load(behavior, neural)
        self.assertEqual(len(pairs), 75)
        for i, row in enumerate(pairs):
            d, s = i // 25 + 1, i % 25 + 1
            self.assertEqual((row["day"], row["participant_id"]), (f"day{d}", f"sub-{s:02d}"))
            self.assertEqual((row["total_questions"], row["correct_answers"]), (50, s + d))
            self.assertEqual(row["accuracy"], (s + d) / 50)
            self.assertEqual(row["eeg_r"], (s - 10 * d) / 100)
        self.assertEqual(hashes, {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (self.b, self.n)})

    def test_missing_and_duplicate_keys_rejected_in_either_input(self):
        for table in ("behavior", "neural"):
            for change in ("missing", "duplicate"):
                with self.subTest(table=table, change=change):
                    b, n = example_tables()
                    records = b if table == "behavior" else n
                    if change == "missing":
                        records.pop()
                    else:
                        records[-1] = records[0].copy()  # still exactly 75 rows
                    with self.assertRaises(ValueError):
                        self.load(b, n)

    def test_schema_cannot_substitute_other_accuracy_or_correlation_metrics(self):
        for bh, nh in ((BH[:-1], NH), (BH, tuple(name for name in NH if name != METRIC))):
            with self.subTest(headers=(bh, nh)):
                with self.assertRaises(ValueError):
                    self.load(*example_tables(), bh=bh, nh=nh)

    def test_unexpected_ids_and_invalid_values_rejected(self):
        for table, field, value in (
            ("b", "participant_id", "sub-26"), ("b", "session_id", "ses-day4"),
            ("n", "subject", "sub-26"), ("n", "day", "day4"),
            ("b", "total_questions", 0), ("b", "correct_answers", "2.5"),
            ("b", "correct_answers", 51), ("b", "correct_answers", -1),
            ("b", "comprehension_accuracy", "NaN"), ("b", "comprehension_accuracy", 0.5),
            ("n", METRIC, "NaN"), ("n", METRIC, "inf"), ("n", METRIC, 1.01),
        ):
            with self.subTest(table=table, field=field, value=value):
                b, n = example_tables()
                (b if table == "b" else n)[0][field] = value
                with self.assertRaises(ValueError):
                    self.load(b, n)


if __name__ == "__main__":
    unittest.main()
