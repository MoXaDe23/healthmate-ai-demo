"""Train, benchmark, and export HealthMate AI's calibrated ML ensemble (`model.joblib`).

Runs zero-leakage deduplicated 5-fold cross-validation, held-out Testing.csv evaluation,
and partial-symptom stress tests (40% / 50% / 60% dropout) across 6 candidate models.
"""

from __future__ import annotations

import os
import pandas as pd

from healthmate.ml import train_and_benchmark

TRAIN_PATH = os.path.join("data", "Training.csv")
TEST_PATH = os.path.join("data", "Testing.csv")
MODEL_PATH = "model.joblib"


def main() -> None:
    payload = train_and_benchmark(
        train_csv=TRAIN_PATH,
        test_csv=TEST_PATH,
        model_path=MODEL_PATH,
    )
    card = payload["model_card"]
    audit = card["train_audit"]
    leak = card["leakage_audit"]

    print(f"HealthMate AI v{card['version']} — ML Training & Disjoint Benchmark Report")
    print("=" * 76)
    print(f"Production Model : {card['production_model']}")
    print(f"scikit-learn     : {card['sklearn_version']}")
    print(f"Artifact         : {MODEL_PATH} ({card['artifact_size_kb']} KB, compress=3)")
    print(
        f"Leakage Audit    : Training.csv ({audit['raw_rows']} -> {leak['unique_training_rows']} unique) | "
        f"Testing.csv ({leak['testing_csv_exact_overlap']}/{leak['raw_testing_rows']} exact overlap excluded)"
    )
    print(
        f"Disjoint Split   : {leak['combined_unique_profiles']} unique profiles -> "
        f"{leak['disjoint_dev_rows']} dev ({leak['cv_folds']}-fold CV) / "
        f"{leak['disjoint_test_rows']} disjoint test (verified overlap: {leak['disjoint_overlap_verified']})"
    )
    print("-" * 76)
    bench_df = pd.DataFrame(card["benchmarks"])
    cols = [
        "model",
        "cv5_top1",
        "cv5_top3",
        "cv5_partial60_top1",
        "cv5_partial60_top3",
        "heldout_test_top1",
        "heldout_partial50_top3",
    ]
    print(bench_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
