"""Run the numerical checks and optionally regenerate the manuscript figures."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true",
                        help="also recompute data and regenerate all three paper figures")
    args = parser.parse_args()
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MPLBACKEND", "Agg")
    env["PATH"] = env.get("PATH", "") + os.pathsep + "/Library/TeX/texbin"
    with tempfile.TemporaryDirectory(prefix="trading-mpl-") as cache:
        env.setdefault("MPLCONFIGDIR", cache)
        commands = [
            ["-c", "from check_and_plot import check; check()"],
            ["check_bessel_predictors.py"],
            ["check_signal_selection.py"],
            ["check_boundaries.py"],
            ["check_cutoff_filters.py"],
            ["check_initial_history.py"],
            ["check_convex_costs.py"],
            ["-c", "from check_fractional_predictors import checks; checks()"],
            ["-c", "from plot_max_causal_value import make_data; make_data()"],
        ]
        if args.figures:
            commands += [[script] for script in (
                "plot_four_cases.py", "plot_predictor_paths.py", "plot_value_heatmap.py")]
        for command in commands:
            print("Running:", " ".join(command), flush=True)
            subprocess.run([sys.executable, *command], cwd=HERE, env=env, check=True)
    print("PASS: reproduction completed", flush=True)


if __name__ == "__main__":
    main()
