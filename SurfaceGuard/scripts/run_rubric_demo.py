from pathlib import Path
import sys
import argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surfaceguard.rubric.unit1_oop import run_unit1
from surfaceguard.rubric.unit2_statistics import run_unit2
from surfaceguard.rubric.unit3_numpy_numba import run_unit3
from surfaceguard.rubric.unit4_storage import run_unit4
from surfaceguard.rubric.unit5_spark_dl import run_unit5


def main():
    parser = argparse.ArgumentParser(
        description="Run all five SurfaceGuard rubric demonstrations."
    )
    parser.add_argument(
        "--skip-spark",
        action="store_true",
        help="Skip Unit V, which requires Java and PySpark."
    )
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "data" / "manifests" / "split.csv")
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "artifacts" / "rubric")
    )
    args = parser.parse_args()

    manifest = Path(args.manifest)
    output = Path(args.output)

    if not manifest.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest}"
        )

    print("\n=== UNIT I: OOP AND PANDAS ===")
    print(run_unit1(str(manifest), str(output)))

    print("\n=== UNIT II: STATISTICS AND SCIKIT-LEARN ===")
    print(run_unit2(str(manifest), str(output)))

    print("\n=== UNIT III: NUMPY AND NUMBA ===")
    print(run_unit3(str(manifest), str(output)))

    print("\n=== UNIT IV: STORAGE AND VISUALIZATION ===")
    print(run_unit4(str(manifest), str(output)))

    if not args.skip_spark:
        print("\n=== UNIT V: PYSPARK AND PYTORCH ===")
        print(run_unit5(str(manifest), str(output)))

    print("\nALL REQUESTED RUBRIC DEMONSTRATIONS COMPLETED.")


if __name__ == "__main__":
    main()
