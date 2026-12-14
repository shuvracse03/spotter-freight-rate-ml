# Freight Rate Prediction Challenge – Solution

Predicts `posted_rate` for the 12,000 loads in `data/validation.csv` with a two-stage LightGBM (static load model + day-level market effect). See `reports/report.docx` for the validation approach, results and the December chart.

## Results (forward-in-time validation, MAPE)

| Test | Direct LightGBM | Final model |
|---|---|---|
| 3 forward folds (2-month horizon) | 5.29% | **4.50%** |
| New cities + forward in time | 6.81% | **4.82%** |

(On label-clean rows: 3.00% / 2.16% and 4.45% / 2.36%. About 1.4% of training labels are corrupted and unpredictable.)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce

```bash
python -m src.eda              # EDA figures + reports/eda_summary.json
python -m src.clean            # cleaning audit -> reports/cleaning_audit.json
python -m src.validate         # split design figure + baseline results
python -m src.evaluate_final   # cross-validated comparison, slices, diagnostics (~10 min)
python -m src.predict          # final fit; writes validation_predictions.csv and fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.make_report      # regenerates reports/report.docx
```

Only `src.predict` is needed to regenerate the submission files (about 1 minute). `python -m src.experiments stage2|stage3|stage4|stage5|stage6` reruns the ablations behind the model choice.

## Layout

- `data/` – inputs (`train_test.csv`, `validation.csv`, template, December inputs)
- `src/clean.py` – feature cleaning and label-noise flag
- `src/features.py` – feature groups (no calendar-month features, by design)
- `src/dayeffect.py` – final two-stage model
- `src/validate.py` – temporal, rolling, unseen-city and forward-city folds, metrics, baselines
- `src/model.py`, `src/regional.py`, `src/experiments.py` – direct LightGBM and ablation code
- `src/predict.py` – final fit and predictions
- `reports/` – report, figures, CSV/JSON results, Loom script
- `validation_predictions.csv`, `scorer_results/candidate_december.png` – submission outputs

## Submit

- GitHub repository containing code, dependencies and run instructions (this repo)
- `validation_predictions.csv`
- `reports/report.docx` (validation / split approach and `candidate_december.png`)
- 2–3 minute Loom link: _add link here_
