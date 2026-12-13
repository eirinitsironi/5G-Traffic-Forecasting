"""
Pipeline Runner - 5G Traffic Forecasting (Tasks 2, 3, 4, 5)
==================================================================
Usage:
    python run_pipeline.py                        # fetches dataset from GitHub URL
    python run_pipeline.py path/to/amazon.csv     # uses local CSV file
"""
import os
import sys
import time
import subprocess

STEPS = [
    ("Task 2: Data Preprocessing",           "preprocessing.py",            True),
    ("Task 3: Univariate Forecasting",       "univariate.py",               True),
    ("Task 4: Multivariate Forecasting",     "multivariate_forecasting.py", True),
    ("Task 5: Evaluation & Comparison",      "evaluation_task5.py",          False),
]


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else None
    t_total = time.perf_counter()

    print("=" * 70)
    print(" 5G TRAFFIC FORECASTING - FULL AUTOMATED PIPELINE")
    print("=" * 70)

    for idx, (label, script, accepts_path) in enumerate(STEPS, start=1):
        script_path = os.path.join(base_dir, script)
        if not os.path.exists(script_path):
            print(f"\n[ERROR] Missing file: {script_path}")
            sys.exit(1)

        cmd = [sys.executable, script_path]
        if accepts_path and csv_arg:
            cmd.append(csv_arg)

        print(f"\n[{idx}/{len(STEPS)}] Running {label} ({script})...")
        t0 = time.perf_counter()
        try:
            subprocess.run(cmd, check=True, cwd=base_dir)
        except subprocess.CalledProcessError as e:
            print(f"\n[FAILED] {script} exited with code {e.returncode}. Pipeline aborted.")
            sys.exit(e.returncode)

        print(f"[DONE] {label} finished in {time.perf_counter() - t0:.1f}s")

    print("\n" + "=" * 70)
    print(f" ALL TASKS COMPLETED SUCCESSFULLY in {time.perf_counter() - t_total:.1f}s")
    print(" Outputs: preprocessing_overview.png, univariate_results/,")
    print("          multivariate_results/, task5_results/")
    print("=" * 70)


if __name__ == "__main__":
    main()