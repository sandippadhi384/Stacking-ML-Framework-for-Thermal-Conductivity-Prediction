# Optional: explain the two base models using the saved arrays.
# This is not a SHAP decomposition of the final SVR stacking model.
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import shap
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, default=ROOT)
parser.add_argument("--output", type=Path, default=ROOT / "SHAP_results")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
model_dir = args.source / "trained_models"
data = np.load(args.source / "Dataset" / "model_inputs.npz", allow_pickle=False)
x_train, x_test = data["x_train"], data["x_test"]
feature_names = data["feature_names"]
ann = load_model(model_dir / "ann_model.keras", compile=False)
gb = joblib.load(model_dir / "gb_model.joblib")

ann_explainer = shap.DeepExplainer(ann, x_train)
gb_explainer = shap.TreeExplainer(gb)
for name, explainer in [("ANN", ann_explainer), ("GB", gb_explainer)]:
    values = np.asarray(explainer.shap_values(x_test)).reshape(x_test.shape)
    np.savez_compressed(args.output / (name + "_SHAP.npz"), values=values,
                        features=x_test, feature_names=feature_names)
    importance = pd.DataFrame({"Feature": feature_names,
                               "Mean_absolute_SHAP": np.abs(values).mean(axis=0)})
    importance.sort_values("Mean_absolute_SHAP", ascending=False).to_csv(
        args.output / (name + "_importance.csv"), index=False)
