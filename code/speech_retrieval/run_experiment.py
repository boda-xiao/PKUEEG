#!/usr/bin/env python3
"""Reproduce section 4.4 from OpenNeuro ds008834 v1.0.4 (envelope, Wav2Vec2, BERT).

The default route checks the native derivatives, interpolates the two 50-Hz
streams within each story and trains the frozen ridge decoder. A separate,
explicit --config invocation retains the historical/custom decoder interface.
"""
import argparse
import json
from pathlib import Path
import re
import sys

from verify_run import digest_file

HERE = Path(__file__).resolve().parent
CHECKOUT = HERE.parents[1]
MANIFEST = HERE / "inputs_1.0.4.json"


def expected_files():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if (manifest["dataset"], manifest["version"]) != ("ds008834", "1.0.4"):
        raise ValueError("Wrong input manifest; expected ds008834 v1.0.4")
    files, eeg, code = (manifest[k] for k in ("features", "eeg", "core"))
    for table, count, width in ((files, 200, 64), (eeg, 1250, 64), (code, 7, 40)):
        if len(table) != count or not all(
            not Path(rel).is_absolute() and ".." not in Path(rel).parts
            and re.fullmatch(f"[a-f0-9]{{{width}}}", value)
            for rel, value in table.items()
        ):
            raise ValueError("Incomplete or invalid input manifest")
    return files, eeg, code


def check(path, expected, git=False):
    if not path.is_file() or digest_file(path, git) != expected:
        raise ValueError(f"Missing file or content mismatch: {path}. Use the v1.0.4 "
                         "file contents (not git-annex pointers) and the pinned decoder.")


def verify(dataset, checkout):
    features, eeg, code = expected_files()
    for root, table, is_git in ((checkout, code, True), (dataset, features, False),
                                (dataset, eeg, False)):
        for rel, digest in sorted(table.items()):
            check(root / rel, digest, is_git)
    return {"status": "PASS", "dataset": "ds008834", "version": "1.0.4",
            "refreshed_features": len(features), "eeg_trials": len(eeg),
            "pinned_core_files": len(code), "manifest_sha256": digest_file(MANIFEST)}


def paths(args):
    dataset = args.dataset.resolve(strict=True)
    stimulus = dataset / "derivatives/stimulus_features"
    return argparse.Namespace(
        dataset=dataset, checkout=CHECKOUT, out=args.work,
        env100=stimulus / "envelope/envelope_100hz",
        wav50=stimulus / "wav2vec2/wav2vec2_layer9_50hz",
        bert50=stimulus / "bert/time_aligned/bert_50hz",
        bert_pattern="story-{trial:02d}_bert.npy",
        wav_pattern="story-{trial:02d}_wav2vec2-layer9.npy",
        workers=args.workers, threads=args.threads)


def main():
    if any(a == "--config" or a.startswith("--config=") for a in sys.argv[1:]):
        from ridge_decoder import main as custom_run
        print("Custom configuration mode; not the verified v1.0.4 reproduction.", file=sys.stderr)
        return custom_run()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
                        help="Root of the downloaded OpenNeuro ds008834 v1.0.4 dataset")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-only", action="store_true", help="Read-only input integrity check")
    action.add_argument("--work", type=Path, help="New output directory outside dataset and repository")
    parser.add_argument("--workers", type=int, choices=range(1, 26), default=8)
    parser.add_argument("--threads", type=int, default=3, help="BLAS threads per worker (default: 3)")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not args.dataset.is_dir():
        parser.error("--dataset must be an existing directory")
    direct = paths(args)
    if args.work is not None:
        out = args.work.resolve()
        if out.exists() or any(out.is_relative_to(r) or r.is_relative_to(out)
                               for r in (direct.dataset, direct.checkout)):
            parser.error("--work must be new and disjoint from dataset and checkout")
        if out.drive != direct.dataset.drive:
            parser.error("--work and --dataset must be on the same drive for portable relative paths")
    audit = verify(direct.dataset, direct.checkout)
    print(json.dumps(audit), flush=True)
    if not args.check_only:
        from run_linear import run
        run(direct, audit)


if __name__ == "__main__":
    main()
