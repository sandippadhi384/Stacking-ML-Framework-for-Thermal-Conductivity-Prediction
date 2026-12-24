# Prediction using the saved models. No feature generation or model training.
import argparse
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, default=ROOT)
parser.add_argument("--features", type=Path, default=None)
parser.add_argument("--formula", default="SrSnO3")
parser.add_argument("--output", type=Path, default=Path("prediction.csv"))
args = parser.parse_args()

model_dir = args.source / "trained_models"
dataset4 = pd.read_csv(args.features or args.source / "Dataset" / "cleaned_features.csv")
with open(model_dir / "feature_names.json") as f:
    feature_names = json.load(f)

srca = dataset4.loc[dataset4["Chemical Formula"] == args.formula].copy()
if srca.empty:
    raise ValueError("Formula not found in the feature CSV.")
z = srca[feature_names]
imputer = joblib.load(model_dir / "imputer.joblib")
sc = joblib.load(model_dir / "scaler.joblib")
ann = load_model(model_dir / "ann_model.keras", compile=False)
gb = joblib.load(model_dir / "gb_model.joblib")
meta_model = joblib.load(model_dir / "stacking_meta_svr.joblib")

x_srca2 = sc.transform(imputer.transform(z))
gb_pred_new = gb.predict(x_srca2)
ann_pred_new = ann.predict(x_srca2, verbose=0).reshape(-1)
X_new_meta = np.column_stack((gb_pred_new, ann_pred_new))
y_pred2 = meta_model.predict(X_new_meta)

extracted = pd.DataFrame({
    "Temperature": srca["Temperature(K)"].values,
    "ANN": ann_pred_new,
    "GB": gb_pred_new,
    "thermal_conductivity": y_pred2
})
if args.features is None and args.formula == "SrSnO3":
    saved = pd.read_csv(args.source / "results" / "Stacking_prediction.csv")
    np.testing.assert_allclose(extracted.to_numpy(), saved.to_numpy(), rtol=1e-5, atol=1e-6)
    print("Saved SrSnO3 predictions reproduced.")
extracted.to_csv(args.output, index=False)
print(extracted)
print("Saved:", args.output)
