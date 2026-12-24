# Machine Learning for Thermal Transport in Oxide Materials

Composition- and temperature-based prediction of thermal conductivity using an artificial neural network (ANN), gradient boosting (GB), and an SVR stacking model, including SrSnO3 predictions.

## Files

| Location | Content |
| --- | --- |
| Dataset/ | Original Excel workbook, cleaned feature CSV, scaled model arrays and split indices |
| feature generation/feature_extraction.py | Composition descriptors and original feature cleaning |
| models/train_models.py | ANN, GB and SVR training and export |
| models/predict.py | Load the trained models and predict without training |
| models/plot_results.py | Plot saved predictions without training |
| models/SHAP_analysis.py | Optional base-model SHAP analysis |
| trained_models/ | All three trained models, fitted preprocessing, ordered feature names and training metadata |
| results/ | Metrics, predictions and ANN training history |
| notebooks/Train_and_save.ipynb | Complete Colab workflow, starting with the original Excel workbook |
| requirements.txt | Package versions recorded in the saved training run |

## Environment

Use Python 3.13.18 and the recorded package versions where available. Create a fresh environment, then run from the repository root:

```bash
pip install -r requirements.txt
```

The serialized scikit-learn objects require the original scikit-learn version (1.6.1); loading with a newer version is not guaranteed to work. Only load joblib files from trusted sources.

## Use the trained models (no training)

```bash
python models/predict.py
python models/plot_results.py
```

The first command loads the saved ANN, GB, SVR, imputer and scaler, uses the saved 331-feature order and predicts SrSnO3 at the 26 saved temperatures. It compares against the stored predictions. Output: prediction.csv. To use a different already-featurized CSV, provide --features and --formula. The CSV must have the same feature definitions and names; raw chemical formula input alone is not supported by this script.

## Regenerate features and train

For Colab, open notebooks/Train_and_save.ipynb, upload the original Excel workbook, and run in order. A new model bundle is downloaded at the end.

Alternatively:

```bash
python "feature generation/feature_extraction.py"
python models/train_models.py --source regenerated_features
```

To train from the supplied cleaned CSV without regenerating features:

```bash
python models/train_models.py
```

Feature extraction creates regenerated_features; training creates a timestamped folder in regenerated_runs. Neither overwrites the released trained files.

The original workflow retains 331 features, splits 2,386 measured rows with random_state=42, and removes training-target outliers using a three-standard-deviation rule. The imputer and scaler are fitted on 2,129 retained training rows. The 239-row historical subset is used for ANN early stopping and to fit the SVR on [GB, ANN] outputs in that order.

## Optional SHAP

Install SHAP compatible with the recorded TensorFlow and scikit-learn versions, then run `python models/SHAP_analysis.py`. This computes base-model SHAP, not a final stacking-model SHAP decomposition. SHAP values were not included in the supplied trained bundle; this optional script has not been runtime-tested here.

## Saved run and interpretation

The released models are newly regenerated models, not the lost original trained weights. The original notebook workflow was retained, with seed control for reproducibility; hardware and library differences can change training results. The 10% subset is **not an independent test set for the stacking model** because it is used to fit the SVR, and it is also used for ANN early stopping. Splitting is row-level, not composition-disjoint. These outputs should not be presented as independent generalization estimates or assumed identical to the paper.

| Model | Historical subset R² | MAE (W/mK) | RMSE (W/mK) |
| --- | ---: | ---: | ---: |
| ANN | 0.939084 | 0.280714 | 0.509166 |
| GB | 0.917283 | 0.346843 | 0.593322 |
| Stacking | 0.935639 | 0.263985 | 0.523364 |

See results/model_performance.csv for full precision and training metrics. The uploaded run records a successful reload check. The package audit separately checked hashes, feature order, cached inputs against saved preprocessing statistics, GB and SVR predictions, and metrics; the ANN archive was structurally checked, but TensorFlow was unavailable for independent ANN execution.

## Reference

S. K. Sahu, S. K. Padhi, R. R. Mohapatra, and P. Padhan, “Thermal Transport in SrSnO3 Revealed by First-Principles Theory, Raman Thermometry, and Machine Learning,” *Journal of Materials Chemistry A*.

Please cite the paper when using the workflow or data. Confirm dataset redistribution rights and choose a suitable license before making the repository public.
