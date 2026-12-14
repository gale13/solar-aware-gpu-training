"""Plot rooftop power, GPU training outcomes, and scheduling performance."""
from pathlib import Path
import os
import subprocess
import sys
from setup_inputs import prepare

root = Path(__file__).resolve().parent
prepare()
for script in ["pv_testbed/plot.py", "energy_sourcing/plot.py", "training_intensity/plot.py", "gpu_calibration/plot.py"]:
    subprocess.run([sys.executable, str(root/script)], check=True,
                   env={**os.environ, "MPLBACKEND": "Agg"})
print("Figures written to",root / "build")
