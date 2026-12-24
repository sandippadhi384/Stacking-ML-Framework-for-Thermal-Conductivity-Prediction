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
parser.add_argument("--data", type=Path, default=ROOT / "Dataset" / "Final ML Datasets - Copy.xlsx")
parser.add_argument("--output", type=Path, default=ROOT / "regenerated_features")
args = parser.parse_args()
DATA_FILE = args.data.resolve()
out = args.output.resolve()
if out.exists():
    raise FileExistsError("Choose a new --output folder so existing files are not overwritten.")
data_dir = out / "Dataset"
model_dir = out / "trained_models"
for folder in [data_dir, model_dir]:
    folder.mkdir(parents=True)

dataset = pd.read_excel(DATA_FILE)
dataset2 = dataset.copy()

required_columns = ["Chemical Formula", "Temperature(K)", "Thermal Conductivity(W/mK)"]
if dataset.columns.tolist() != required_columns:
    raise ValueError("The Excel columns do not match the original notebook.")

if dataset.shape != (2386, 3):
    raise ValueError(f"Expected original dataset shape (2386, 3), obtained {dataset.shape}.")

if dataset[required_columns].isna().any().any():
    raise ValueError("Unexpected missing values in the original workbook.")

if (dataset["Chemical Formula"] == "SrSnO3").any():
    raise ValueError("The original workbook should not include the appended SrSnO3 rows.")

shutil.copy2(DATA_FILE, data_dir / DATA_FILE.name)
print("Original dataset shape:", dataset.shape)
print("Output folder:", out)

srca=pd.DataFrame({"temperature1(K)":[80,90,100,120,140,160,180,200,220,240,260,280,300,303,323,373,423,473,523,573,623,673,723,773,823,873]})
srca["Chemical Formula"]="SrSnO3"
srca["Temperature(K)"]=[80,90,100,120,140,160,180,200,220,240,260,280,300,303,323,373,423,473,523,573,623,673,723,773,823,873]
srca["Thermal Conductivity(W/mK)"]=0
srca.drop(columns=["temperature1(K)"],axis=1,inplace=True)

dataset2=pd.concat([dataset2,srca])
dataset2.reset_index(drop=True,inplace=True)
print("Dataset with prediction rows:", dataset2.shape)

from matminer.featurizers.conversions import StrToComposition

converter = StrToComposition()
dataset2 = converter.featurize_dataframe(dataset2, "Chemical Formula")

from matminer.featurizers.composition import ElementProperty
ep_feat = ElementProperty.from_preset(preset_name="deml")
dataset3 = ep_feat.featurize_dataframe(dataset2, col_id="composition",ignore_errors=True)

from matminer.featurizers.composition import ElementProperty
ep_feat = ElementProperty.from_preset(preset_name="magpie")
dataset3 = ep_feat.featurize_dataframe(dataset3, col_id="composition")
print("After DEML and Magpie:", dataset3.shape)

# 1. Element fractions (composition one-hot encoding)
from matminer.featurizers.composition import ElementFraction
ef_feat = ElementFraction()
dataset3 = ef_feat.featurize_dataframe(dataset3, "composition", ignore_errors=True)

#2. stoichiometry
from matminer.featurizers.composition import Stoichiometry
ef_feat = Stoichiometry()
dataset3 = ef_feat.featurize_dataframe(dataset3, "composition", ignore_errors=True)

# 3. Atomic orbitals (HOMO/LUMO levels)
from matminer.featurizers.composition import AtomicOrbitals
ao_feat = AtomicOrbitals()
dataset3 = ao_feat.featurize_dataframe(dataset3, "composition", ignore_errors=True)

# 4. Yang solid solution descriptors (mixing entropy, etc.)
from matminer.featurizers.composition import YangSolidSolution
yang_feat = YangSolidSolution()
dataset3 = yang_feat.featurize_dataframe(dataset3, "composition", ignore_errors=True)
#dataset3["Yang delta"]=dataset3["Yang delta"].fillna(dataset3["Yang delta"].mean())

# 5. Meredig features (classic hand-crafted descriptors)
from matminer.featurizers.composition import Meredig
meredig_feat = Meredig()
dataset3 = meredig_feat.featurize_dataframe(dataset3, "composition", ignore_errors=True)
print("After all feature generation:", dataset3.shape)

nan_list=[]
for i in range(5,len(dataset3.columns)):
  if dataset3[dataset3.columns[i]].isnull().sum()>250:
    nan_list.append(i)
missing_columns = dataset3.columns[nan_list].tolist()
print("Features with more than 250 missing values:", len(missing_columns))
dataset3.drop(dataset3.columns[nan_list], axis=1, inplace=True)

from sklearn.preprocessing import OneHotEncoder

encoders = {}
categorical_columns = [
    "LUMO_element", "LUMO_character",
    "HOMO_element", "HOMO_character"
]

# Same encoding order as the original notebook.
for col in categorical_columns:
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded = enc.fit_transform(dataset3[[col]])
    encoded_df = pd.DataFrame(
        encoded,
        columns=enc.get_feature_names_out([col]),
        index=dataset3.index
    )
    dataset3 = pd.concat([dataset3.drop(columns=[col]), encoded_df], axis=1)
    encoders[col] = enc

joblib.dump(encoders, model_dir / "encoders.joblib")
print("After one-hot encoding:", dataset3.shape)

std_zero_columns=[]
for i in range(8,len(dataset3.columns)):
  if dataset3.iloc[:,i].std()==0:
    std_zero_columns.append(dataset3.columns[i])
print("Zero standard deviation features:", len(std_zero_columns))
for i in std_zero_columns:
  dataset3.drop(i,axis=1,inplace=True)
print("After zero standard deviation removal:", dataset3.shape)

dataset4 = dataset3.copy()

# Identify duplicate columns by content as in the original notebook.
dup_cols = []
for i in range(len(dataset3.columns)):
    for j in range(i + 1, len(dataset3.columns)):
        if dataset3.iloc[:, i].equals(dataset3.iloc[:, j]):
            dup_cols.append(dataset3.columns[j])

print("Duplicate columns by content:", len(dup_cols))

duplicate_columns = [
    'MagpieData mean Number', 'mean Number', 'MagpieData minimum AtomicWeight',
    'MagpieData maximum AtomicWeight', 'MagpieData range AtomicWeight', 'MagpieData mean AtomicWeight',
    'mean AtomicWeight', 'MagpieData mean Row', 'mean Row',
    'MagpieData minimum MeltingT', 'MagpieData maximum Electronegativity', 'range Number',
    'mean Number', 'mean AtomicWeight', 'mean Column',
    'mean Row', 'range Electronegativity', 'mean Electronegativity',
    'MagpieData maximum NsUnfilled', 'MagpieData range NsUnfilled', 'avg s valence electrons',
    'avg p valence electrons', 'avg d valence electrons', 'MagpieData range NfValence',
    'avg f valence electrons', 'MagpieData range NsUnfilled', 'MagpieData range NdUnfilled',
    'MagpieData range NfUnfilled', 'MagpieData range GSbandgap', 'MagpieData range GSmagmom',
    'Li fraction', 'C fraction', 'N fraction',
    'O fraction', 'Na fraction', 'Mg fraction',
    'Al fraction', 'Si fraction', 'P fraction',
    'S fraction', 'Cl fraction', 'Ca fraction',
    'Sc fraction', 'Ti fraction', 'Cr fraction',
    'Mn fraction', 'Fe fraction', 'Co fraction',
    'Ni fraction', 'Cu fraction', 'Zn fraction',
    'Ga fraction', 'Ge fraction', 'As fraction',
    'Se fraction', 'Br fraction', 'Sr fraction',
    'Y fraction', 'Zr fraction', 'Nb fraction',
    'Mo fraction', 'Ru fraction', 'Ag fraction',
    'Cd fraction', 'In fraction', 'Sn fraction',
    'Sb fraction', 'Te fraction', 'I fraction',
    'Cs fraction', 'Ba fraction', 'La fraction',
    'Ce fraction', 'Pr fraction', 'Nd fraction',
    'Sm fraction', 'Eu fraction', 'Gd fraction',
    'Dy fraction', 'Ho fraction', 'Er fraction',
    'Tm fraction', 'Yb fraction', 'Lu fraction',
    'Hf fraction', 'Ta fraction', 'W fraction',
    'Tl fraction', 'Pb fraction', 'Bi fraction',
    'U fraction', 'Pu fraction', 'HOMO_element_As',
    'HOMO_element_Co', 'HOMO_element_Cr', 'HOMO_element_Dy',
    'HOMO_element_Er', 'HOMO_element_Eu', 'HOMO_element_La',
    'HOMO_element_Mn', 'HOMO_element_Nd', 'HOMO_element_Ru',
    'HOMO_element_Sm', 'HOMO_element_Ta', 'HOMO_element_Yb',
    'LUMO_character_nan', 'HOMO_element_nan', 'HOMO_character_nan',
    'HOMO_element_nan', 'HOMO_character_nan', 'HOMO_character_nan',
]

# Use the original manually specified list, not a new dynamic selection.
missing = [col for col in duplicate_columns if col not in dataset4.columns]

cleaning_info = {
    "missing_value_columns": missing_columns,
    "zero_std_columns": std_zero_columns,
    "detected_duplicate_columns": dup_cols,
    "original_duplicate_list": duplicate_columns,
    "missing_from_original_duplicate_list": missing,
    "columns_before_manual_drop": dataset4.columns.tolist()
}
with open(model_dir / "feature_cleaning.json", "w") as f:
    json.dump(cleaning_info, f, indent=4)

if missing:
    print("Missing original columns:", missing)
    print("Cleaning diagnostics saved:", model_dir / "feature_cleaning.json")
    raise ValueError("Feature names differ from the original notebook. Check before training.")

dataset4.drop(duplicate_columns, axis=1, inplace=True)
print("Cleaned dataset shape:", dataset4.shape)

# Keep dataset4 unchanged in memory; remove the Composition object only for CSV.
dataset4.drop(columns=["composition"]).to_csv(
    data_dir / "cleaned_features.csv", index=False
)

x1 = dataset4.drop(
    ["Chemical Formula", "composition", "Thermal Conductivity(W/mK)"],
    axis=1
)
x = x1.iloc[:2386, :]
z = x1.iloc[2386:, :]
y = dataset4.loc[:2385, "Thermal Conductivity(W/mK)"]

feature_names = x1.columns.tolist()

with open(model_dir / "feature_names.json", "w") as f:
    json.dump(feature_names, f, indent=4)

print("Cleaned CSV:", data_dir / "cleaned_features.csv")
print("x shape:", x.shape)
print("z shape:", z.shape)
print("y shape:", y.shape)

if x.shape != (2386, EXPECTED_FEATURES) or z.shape != (26, EXPECTED_FEATURES):
    raise ValueError(
        f"Expected {EXPECTED_FEATURES} features; got {x.shape[1]}. "
        "The cleaned CSV and feature names have been saved. "
        "Review before training."
    )

if not x1.columns.is_unique:
    raise ValueError("Duplicate feature names found.")

if not all(pd.api.types.is_numeric_dtype(x1[col]) for col in x1.columns):
    raise ValueError("Some model input columns are not numeric.")

if np.isinf(x1.to_numpy(dtype=float)).any():
    raise ValueError("Infinite feature values found. Check the feature generation output.")

print("Feature-count check passed.")
