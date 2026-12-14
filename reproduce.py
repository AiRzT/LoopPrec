"""Run the manuscript plotting programs in separate Python processes."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
paper = root / "manuscript"
for name in ("figures", "figure_data"):
    (paper / name).mkdir(parents=True, exist_ok=True)
for name in ('geometry', 'primary_fields', 'architecture', 'ablation_fields', 'ablation', 'literature_fields', 'response_and_budget', 'reuse', 'wall_check', 'solver_comparison', 'noem', 'heldout_atlas'):
    script = paper / ("plot_" + name + ".py")
    args = ["--cases", str(root / "atlas_inputs")] if name == "heldout_atlas" else []
    print("Running", script.name, flush=True)
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(script), *args],
                   cwd=root, check=True)
print("Figures saved under", paper / "figures")
print("Atlas saved to", paper / "Looped_MPM_Biot_3D_Atlas.pdf")
