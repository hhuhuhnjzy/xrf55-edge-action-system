
"""Run the three experiment families in order using locally prepared feature caches."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cache", type=Path, default=ROOT / "cache")
parser.add_argument("--output", type=Path, default=ROOT / "results-rerun")
parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
args = parser.parse_args()
env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
common = ["--cache", str(args.cache.resolve()), "--output", str(args.output.resolve())]
for file in ("experiment_zeroshot.py", "experiment_calibration.py",
             "experiment_incremental.py", "experiment_distillation.py"):
    subprocess.run([sys.executable, "-B", str(ROOT / file), *common, "--device", args.device],
                   check=True, env=env)
subprocess.run([sys.executable, "-B", str(ROOT / "audit_experiments.py"), *common], check=True, env=env)

