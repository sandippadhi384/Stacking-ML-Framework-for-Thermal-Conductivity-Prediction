# Plot the saved results without fitting any models.
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, default=ROOT)
parser.add_argument("--output", type=Path, default=ROOT / "plots")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
results = args.source / "results"

dataset = pd.read_csv(results / "test_prediction_data.csv")
y = dataset["Experimental thermal conductivity(W/mK)"]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
for ax, name, col in zip(axes, ["ANN", "GB", "Stacking"],
                         ["ANN", "GB", "predicted thermal conductivity(W/mK)"]):
    pred = dataset[col]
    lo, hi = min(y.min(), pred.min()), max(y.max(), pred.max())
    ax.scatter(y, pred, s=10, alpha=0.65)
    ax.plot([lo, hi], [lo, hi], "k--")
    ax.set(xlabel="Experimental (W/mK)", ylabel="Predicted (W/mK)", title=name)
fig.suptitle("Historical 10% subset (reused for ANN and SVR fitting)")
fig.tight_layout()
fig.savefig(args.output / "model_performance.png", dpi=300)
plt.close(fig)

dataset = pd.read_csv(results / "Stacking_prediction.csv")
for name, col in [("ANN", "ANN"), ("GB", "GB"), ("Stacking", "thermal_conductivity")]:
    plt.plot(dataset["Temperature"], dataset[col], label=name)
plt.xlabel("Temperature (K)")
plt.ylabel("Thermal conductivity (W/mK)")
plt.legend()
plt.tight_layout()
plt.savefig(args.output / "SrSnO3_prediction.png", dpi=300)
plt.close()
