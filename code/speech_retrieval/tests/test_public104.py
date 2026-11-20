"""Fast, offline regression checks for the public section 4.4 protocol."""
import csv
import hashlib
import itertools
import statistics
import tempfile
import unittest
from pathlib import Path

import numpy as np

import run_experiment
from run_linear import interpolate


TASK = Path(__file__).resolve().parents[1]


class PublicReleaseTests(unittest.TestCase):
    def test_manifest_indexes_expected_stories_subjects_and_pinned_files(self):
        features, eeg, core = run_experiment.expected_files()
        self.assertEqual(len(features), 200)
        for category in ("/envelope/", "/wav2vec2/", "/bert/time_aligned/", "/bert/word_level/"):
            self.assertEqual(sum(category in path for path in features), 50)
        self.assertEqual(len(eeg), 1250)
        for index in range(1, 26):
            self.assertEqual(sum(f"/sub-{index:02d}/" in path for path in eeg), 50)
        self.assertTrue(core)
        for path, expected in core.items():
            payload = (TASK.parents[1] / path).read_bytes()
            blob = b"blob " + str(len(payload)).encode() + b"\0" + payload
            self.assertEqual(hashlib.sha1(blob).hexdigest(), expected, path)

    def test_interpolation_matches_numpy_per_dimension_including_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            for n in (1, 2, 7, 1024, 1025, 2049):
                with self.subTest(n=n):
                    raw = np.random.default_rng(n).normal(size=(n, 4)).astype("float32")
                    src, dest = scratch / f"{n}.npy", scratch / f"{n}-100.npy"
                    np.save(src, raw)
                    interpolate(src, dest)
                    actual = np.load(dest, allow_pickle=False)
                    oracle = np.column_stack([
                        np.interp(np.arange(2 * n), 2 * np.arange(n), col) for col in raw.T
                    ]).astype("float32")
                    np.testing.assert_array_equal(actual, oracle)

    def test_reference_rows_encode_exact_protocol_and_subject_level_sem(self):
        def records(name):
            with (TASK / "reference" / name).open(encoding="utf-8-sig", newline="") as handle:
                return list(csv.DictReader(handle))

        subjects = [f"sub-{i:02d}" for i in range(1, 26)]
        cells = set(itertools.product(("day1", "day2", "day3"), ("envelope", "wav2vec", "bert"), (3, 5, 10)))
        details = {cell: {} for cell in cells}
        def cell(row):
            return row["day"], row["feature"], float(row["window_sec"])

        rows = records("summary_subject.csv")
        self.assertEqual(len(rows), 675)
        for row in rows:
            group = details[cell(row)]
            self.assertNotIn(row["subject"], group)
            accuracy = int(row["n_correct"]) / int(row["n_windows"])
            self.assertAlmostEqual(float(row["accuracy"]), accuracy)
            self.assertEqual(int(row["n_test_trials"]), 2)
            self.assertEqual(float(row["chance_accuracy"]), .2)
            group[row["subject"]] = accuracy
        groups = records("summary_group.csv")
        self.assertEqual(len(groups), len(cells))
        self.assertEqual({cell(row) for row in groups}, cells)
        for row in groups:
            group = details[cell(row)]
            self.assertEqual(set(group), set(subjects))
            self.assertEqual(int(row["n_subjects"]), len(subjects))
            self.assertAlmostEqual(float(row["macro_accuracy_mean"]), statistics.mean(group.values()))
            self.assertAlmostEqual(float(row["macro_accuracy_sem"]),
                                   statistics.stdev(group.values()) / len(group) ** 0.5)


if __name__ == "__main__":
    unittest.main()
