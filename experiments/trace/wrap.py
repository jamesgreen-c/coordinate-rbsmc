"""Run the two TRACE experiments sequentially: python wrap.py."""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent

EXPERIMENTS = [
    [
        "--M", "3",
        "--workers", "3",
        "--burnin", "18000",
        "--samples", "2000",
        "--thin", "20",
        "--saved-paths", "40",
        "--backward-mode", "reduced",
        "--theta-repeat", "50",
        "--N", "128",
    ],
    [
        "--M", "3",
        "--workers", "3",
        "--burnin", "55000",
        "--samples", "5000",
        "--thin", "60",
        "--saved-paths", "40",
        "--backward-mode", "reduced",
        "--theta-repeat", "100",
        "--N", "128",
        "--posterior-results",
        "results/RB_CSMC,N=128,s=2000,b=18000,seed=1234,backward=reduced,Ralpha=infer/",
    ],
]


def main():
    for i, arguments in enumerate(EXPERIMENTS, start=1):
        print(f"\nRunning experiment {i}/{len(EXPERIMENTS)}", flush=True)
        subprocess.run(
            [sys.executable, "-u", str(ROOT / "experiment.py"), *arguments],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()