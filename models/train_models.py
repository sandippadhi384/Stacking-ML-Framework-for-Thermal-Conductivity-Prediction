import numpy as np
import pandas as pd
import json
import joblib
import shutil
import hashlib
import sys
import subprocess
import argparse
from pathlib import Path
from datetime import datetime
from importlib.metadata import version

SEED = 42
EXPECTED_FEATURES = 331
ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, default=ROOT)
args = parser.parse_args()
source = args.source.resolve()
out = ROOT / "regenerated_runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
data_dir = out / "Dataset"
model_dir = out / "trained_models"
result_dir = out / "results"
for folder in [data_dir, model_dir, result_dir]:
    folder.mkdir(parents=True)

DATA_FILE = source / "Dataset" / "Final ML Datasets - Copy.xlsx"
for name in [DATA_FILE.name, "cleaned_features.csv"]:
    shutil.copy2(source / "Dataset" / name, data_dir / name)
for name in ["encoders.joblib", "feature_cleaning.json", "feature_names.json"]:
    shutil.copy2(source / "trained_models" / name, model_dir / name)

dataset4 = pd.read_csv(data_dir / "cleaned_features.csv")
x1 = dataset4.drop(["Chemical Formula", "Thermal Conductivity(W/mK)"], axis=1)
x = x1.iloc[:2386, :]
z = x1.iloc[2386:, :]
y = dataset4.loc[:2385, "Thermal Conductivity(W/mK)"]
srca = dataset4.iloc[2386:, :].copy()
feature_names = x1.columns.tolist()
with open(model_dir / "feature_names.json") as f:
    assert feature_names == json.load(f)
assert x.shape == (2386, EXPECTED_FEATURES)
assert z.shape == (26, EXPECTED_FEATURES)
assert (srca["Chemical Formula"] == "SrSnO3").all()
assert not np.isinf(x1.to_numpy(dtype=float)).any()
print("Output:", out)
print("Historical workflow: the 10% subset is reused for early stopping and SVR fitting.")

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.1,random_state=42)
train_indices_before = y_train.index.to_numpy()
test_indices = y_test.index.to_numpy()

from scipy import stats
z_scores = np.abs(stats.zscore(y_train))
train_mask = z_scores < 3  # Keep only samples within 3 standard deviations
x_train = x_train[train_mask]
y_train = y_train[train_mask]
train_indices = y_train.index.to_numpy()
print("Training samples:", len(y_train))
print("Test samples:", len(y_test))

from sklearn.impute import SimpleImputer
imputer = SimpleImputer(missing_values=np.nan, strategy="mean")
x_train = imputer.fit_transform(x_train)
x_test = imputer.transform(x_test)

from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)

# Apply the same fitted preprocessing to SrSnO3.
z = imputer.transform(z)
x_srca2 = sc.transform(z)

if x_train.shape[1] != EXPECTED_FEATURES or x_test.shape[1] != EXPECTED_FEATURES:
    raise ValueError("The imputer changed the feature count. Check for all-missing columns.")

joblib.dump(imputer, model_dir / "imputer.joblib")
joblib.dump(sc, model_dir / "scaler.joblib")

# Save arrays for later evaluation or SHAP without recomputing features.
np.savez_compressed(
    data_dir / "model_inputs.npz",
    x_train=x_train, x_test=x_test,
    y_train=y_train.to_numpy(), y_test=y_test.to_numpy(),
    x_srca2=x_srca2,
    feature_names=np.asarray(feature_names, dtype="U"),
    train_indices_before=train_indices_before,
    train_indices=train_indices,
    test_indices=test_indices,
    srsno3_temperature=srca["Temperature(K)"].to_numpy()
)

print("Preprocessing objects and model input arrays saved.")
print("x_train:", x_train.shape, "x_test:", x_test.shape)

import tensorflow
from keras.layers import Dense, Input
from keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping

tensorflow.keras.utils.set_random_seed(SEED)

ann = Sequential()
ann.add(Input(shape=(EXPECTED_FEATURES,)))
ann.add(Dense(EXPECTED_FEATURES, activation="relu"))
ann.add(Dense(256, activation="relu"))
ann.add(Dense(128, activation="relu"))
ann.add(Dense(64, activation="relu"))
ann.add(Dense(32, activation="relu"))
ann.add(Dense(16, activation="relu"))
ann.add(Dense(1, activation="relu"))

ann.compile(optimizer="adam", loss="mse", metrics=["mae"])

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

history = ann.fit(
    x_train, y_train,
    batch_size=20,
    epochs=1000,
    validation_data=(x_test, y_test),
    callbacks=[early_stopping]
)

ann.save(model_dir / "ann_model.keras")
pd.DataFrame(history.history).to_csv(result_dir / "ANN_training_history.csv", index_label="epoch")
print("ANN model saved.")

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

ann_train_pred = ann.predict(x_train, verbose=0).reshape(-1)
ann_test_pred = ann.predict(x_test, verbose=0).reshape(-1)

print("ANN training R2:", r2_score(y_train, ann_train_pred))
print("ANN reused subset R2:", r2_score(y_test, ann_test_pred))

y_pred2 = ann.predict(x_srca2, verbose=0).reshape(-1)
extracted = pd.DataFrame({
    "Temperature": srca["Temperature(K)"].values,
    "thermal_conductivity": y_pred2
})
extracted.to_csv(result_dir / "ANN_prediction.csv", index=False)
extracted

from sklearn.ensemble import GradientBoostingRegressor

# random_state is added to make the new training run reproducible.
gb = GradientBoostingRegressor(learning_rate=0.2, max_depth=3, random_state=SEED)
gb.fit(x_train, y_train)

joblib.dump(gb, model_dir / "gb_model.joblib")

gb_train_pred = gb.predict(x_train)
gb_test_pred = gb.predict(x_test)

print("GB training R2:", r2_score(y_train, gb_train_pred))
print("GB held-out subset R2:", r2_score(y_test, gb_test_pred))

y_pred3 = gb.predict(x_srca2)
extracted = pd.DataFrame({
    "Temperature": srca["Temperature(K)"].values,
    "thermal_conductivity": y_pred3
})
extracted.to_csv(result_dir / "GB_prediction.csv", index=False)
extracted

from sklearn.svm import SVR

gb_pred = gb.predict(x_test)
ann_pred = ann.predict(x_test, verbose=0).reshape(-1)

X_val_meta = np.column_stack((gb_pred, ann_pred))

meta_model = SVR(kernel="rbf")
meta_model.fit(X_val_meta, y_test)

joblib.dump(meta_model, model_dir / "stacking_meta_svr.joblib")

y_test_pred = meta_model.predict(X_val_meta)
X_train_meta = np.column_stack((gb_train_pred, ann_train_pred))
y_train_pred = meta_model.predict(X_train_meta)

print("Stacking model saved.")
print("Stacking reused subset R2:", r2_score(y_test, y_test_pred))

results = []

for name, train_pred, test_pred in [
    ("ANN", ann_train_pred, ann_test_pred),
    ("GB", gb_train_pred, gb_test_pred),
    ("Stacking", y_train_pred, y_test_pred)
]:
    for subset, true, pred in [
        ("Training", y_train, train_pred),
        ("Historical 10% subset", y_test, test_pred)
    ]:
        results.append({
            "Model": name,
            "Subset": subset,
            "R2": r2_score(true, pred),
            "MAE": mean_absolute_error(true, pred),
            "RMSE": np.sqrt(mean_squared_error(true, pred))
        })

performance = pd.DataFrame(results)
performance.to_csv(result_dir / "model_performance.csv", index=False)
performance

train_predicted = pd.DataFrame({
    "row_index": train_indices,
    "Experimental thermal conductivity(W/mK)": y_train.values,
    "ANN": ann_train_pred,
    "GB": gb_train_pred,
    "predicted thermal conductivity(W/mK)": y_train_pred
})
train_predicted.to_csv(result_dir / "train_prediction_data.csv", index=False)

test_predicted = pd.DataFrame({
    "row_index": test_indices,
    "Experimental thermal conductivity(W/mK)": y_test.values,
    "ANN": ann_test_pred,
    "GB": gb_test_pred,
    "predicted thermal conductivity(W/mK)": y_test_pred
})
test_predicted.to_csv(result_dir / "test_prediction_data.csv", index=False)

# SrSnO3 prediction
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
extracted.to_csv(result_dir / "Stacking_prediction.csv", index=False)
extracted

# Reload all fitted objects and the original feature order.
ann = tensorflow.keras.models.load_model(model_dir / "ann_model.keras", compile=False)
gb = joblib.load(model_dir / "gb_model.joblib")
meta_model = joblib.load(model_dir / "stacking_meta_svr.joblib")
imputer = joblib.load(model_dir / "imputer.joblib")
sc = joblib.load(model_dir / "scaler.joblib")

with open(model_dir / "feature_names.json") as f:
    feature_names = json.load(f)

dataset_saved = pd.read_csv(data_dir / "cleaned_features.csv")
z = dataset_saved.loc[dataset_saved["Chemical Formula"] == "SrSnO3", feature_names]
x_srca2_saved = sc.transform(imputer.transform(z))

gb_saved_pred = gb.predict(x_srca2_saved)
ann_saved_pred = ann.predict(x_srca2_saved, verbose=0).reshape(-1)
X_new_meta = np.column_stack((gb_saved_pred, ann_saved_pred))
stack_saved_pred = meta_model.predict(X_new_meta)

np.testing.assert_allclose(ann_saved_pred, ann_pred_new, rtol=1e-5, atol=1e-6)
np.testing.assert_allclose(gb_saved_pred, gb_pred_new, rtol=1e-5, atol=1e-6)
np.testing.assert_allclose(stack_saved_pred, y_pred2, rtol=1e-5, atol=1e-6)

print("All three saved models reproduce the SrSnO3 predictions.")
print("No model retraining was performed in this cell.")

packages = [
    "numpy", "pandas", "scipy", "scikit-learn",
    "tensorflow", "keras", "matminer", "pymatgen",
    "joblib", "openpyxl", "matplotlib"
]

versions = {package: version(package) for package in packages}

with open(out / "requirements.txt", "w") as f:
    for package in packages:
        f.write(f"{package}=={versions[package]}\n")

with open(out / "requirements-lock.txt", "w") as f:
    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)

training_info = {
    "protocol": "historical workflow, 10% subset reused by ANN early stopping and SVR fitting",
    "feature_count": len(feature_names),
    "training_samples": len(y_train),
    "test_samples": len(y_test),
    "random_state": SEED,
    "meta_feature_order": ["GB", "ANN"],
    "original_workbook_sha256": hashlib.sha256(DATA_FILE.read_bytes()).hexdigest(),
    "cleaned_csv_sha256": hashlib.sha256((data_dir / "cleaned_features.csv").read_bytes()).hexdigest(),
    "software_versions": versions,
    "python": sys.version.split()[0],
    "reload_check": "passed",
    "note": "Newly regenerated weights; not the original saved models. Model fitting uses row-level splits."
}

with open(model_dir / "training_info.json", "w") as f:
    json.dump(training_info, f, indent=4)

print("Software versions and training details saved.")
