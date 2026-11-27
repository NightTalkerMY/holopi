"""Run the complete LARA workflow or regenerate rankings from compact evidence."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent


def run(*arguments: str) -> None:
    subprocess.run([sys.executable, *arguments], check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--qrels", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--full-gpu", action="store_true")
    parser.add_argument("--retail", action="store_true")
    args = parser.parse_args()

    verify = [str(CODE_DIR / "verify_reproducibility.py")]
    if args.candidates:
        verify += ["--candidates", str(args.candidates)]
    if args.qrels:
        verify += ["--qrels", str(args.qrels)]
    if args.evidence:
        verify += ["--evidence", str(args.evidence)]
    run(*verify)

    if args.full_gpu:
        if not args.candidates or not args.qrels:
            raise ValueError("--full-gpu requires --candidates and --qrels")
        common = ["--candidates", str(args.candidates), "--qrels", str(args.qrels)]
        run(str(CODE_DIR / "prepare_query_split.py"), *common)
        run(str(CODE_DIR / "score_cross_encoder.py"), *common)
        run(str(CODE_DIR / "evaluate_rankers.py"))
        run(str(CODE_DIR / "benchmark_batching.py"))

    if args.evidence:
        evidence = args.evidence
        with tempfile.TemporaryDirectory(prefix="lara-evidence-") as temporary:
            temporary_path = Path(temporary)
            if evidence.suffix == ".zip":
                with zipfile.ZipFile(evidence) as archive:
                    archive.extractall(temporary_path)
                matches = list(temporary_path.rglob("lara-ranking-evidence.sqlite3"))
                if len(matches) != 1:
                    raise RuntimeError("Evidence archive must contain one ranking database")
                evidence = matches[0]
                run(
                    str(CODE_DIR / "verify_reproducibility.py"),
                    "--evidence", str(evidence),
                )
            output = temporary_path / "reproduced-ranking"
            run(
                str(CODE_DIR / "evaluate_exported_evidence.py"),
                "--evidence", str(evidence),
                "--output-dir", str(output),
            )
            for name in (
                "tuning_grid_results.csv",
                "test_aggregate_metrics.csv",
                "test_per_query_metrics.csv",
                "statistical_tests.csv",
            ):
                reproduced = output / name
                frozen = PROJECT_DIR / "processed-results" / name
                if sha256(reproduced) != sha256(frozen):
                    raise RuntimeError(f"Reproduced output differs from frozen result: {name}")
            print(f"Compact-evidence ranking reproduction passed: {output}")

    if args.retail:
        run(str(CODE_DIR / "prepare_retail_workload.py"))
        run(
            str(CODE_DIR / "benchmark_batching.py"),
            "--scores", str(PROJECT_DIR / "raw-data" / "retail_workload.sqlite3"),
            "--config", str(PROJECT_DIR / "configs" / "retail_batching_benchmark.json"),
            "--output-dir", str(PROJECT_DIR / "processed-results" / "retail"),
        )

    print("LARA workflow completed successfully.")


if __name__ == "__main__":
    main()
