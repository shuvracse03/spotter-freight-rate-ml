from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
SCORER_DIR = ROOT / "scorer_results"

TRAIN_CSV = DATA_DIR / "train_test.csv"
VALID_CSV = DATA_DIR / "validation.csv"
TEMPLATE_CSV = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_CSV = DATA_DIR / "december_chart_inputs.csv"
PREDICTIONS_CSV = ROOT / "validation_predictions.csv"

TARGET = "posted_rate"
SEED = 42

# Plausible physical limits observed in the data (weights are 5,000-47,500 lb).
WEIGHT_MIN, WEIGHT_MAX = 5_000.0, 47_500.0
