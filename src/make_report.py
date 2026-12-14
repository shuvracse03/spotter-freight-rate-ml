"""Phase 9: build reports/report.docx from the saved experiment outputs (regenerate any time with python -m src.make_report)."""
from __future__ import annotations

import json

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

from . import config as C


def table(doc: Document, df: pd.DataFrame, widths: list[float] | None = None) -> None:
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    t.autofit = False
    for i, c in enumerate(df.columns):
        t.rows[0].cells[i].text = str(c)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = f"{v:,.2f}" if isinstance(v, float) else str(v)
    if widths:
        for i, w in enumerate(widths):
            t.columns[i].width = Inches(w)
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(8.5)
            if widths:
                cell.width = Inches(widths[i])
    doc.add_paragraph()


def figure(doc: Document, path, caption: str, width: float = 6.3) -> None:
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].italic = True
    p.runs[0].font.size = Pt(9)


def bullets(doc: Document, items: list[str]) -> None:
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def main() -> None:
    eda = json.loads((C.REPORT_DIR / "eda_summary.json").read_text())
    audit = json.loads((C.REPORT_DIR / "cleaning_audit.json").read_text())
    pred = json.loads((C.REPORT_DIR / "prediction_summary.json").read_text())
    summ = pd.read_csv(C.REPORT_DIR / "final_cv_summary.csv")
    slices = pd.read_csv(C.REPORT_DIR / "final_slices.csv")

    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.add_heading("Freight Rate Prediction - Machine Learning Engineer Assessment", 0)
    doc.add_paragraph("Target: posted_rate (USD per load). Final model: two-stage LightGBM with a day-level market effect.")

    doc.add_heading("1. Data and key findings", 1)
    bullets(doc, [
        f"Development data: {eda['rows']['train']:,} loads, {eda['date_range']['train'][0]} to {eda['date_range']['train'][1]}. "
        f"Prediction data: {eda['rows']['validation']:,} loads, {eda['date_range']['validation'][0]} to {eda['date_range']['validation'][1]} (no labels).",
        "The prediction set lies entirely in the future of the development set, so the task is a 2-month-ahead forecast.",
        f"{eda['validation_rows_with_unseen_city']:.1%} of prediction loads touch one of 8 cities that never appear in training "
        f"({', '.join(eda['unseen_cities'])}).",
        "Distance explains most of the rate (correlation 0.91). Median rate per mile falls with distance and differs by equipment: "
        + ", ".join(f"{k} {v:.2f}" for k, v in eda["median_rpm_by_equipment"].items()) + " USD/mile.",
        "Beyond distance and equipment, rate per mile rises with weight and with market_index (clean-row correlations 0.30 and 0.33).",
        "market_index follows a strong 7-day cycle and a slow seasonal level. It is the only feature that drifts between development and "
        "prediction data (single-feature drift AUC 0.22; all other features about 0.50).",
        "quote_signal flips between regimes inside the development period (daily mean 1.9 vs 2.3) and its effect on rate flips sign with it. "
        "It improves forward CV when used naively but breaks on a held-out neutral month, so the final model does not use it.",
    ])
    figure(doc, C.FIG_DIR / "02_rate_vs_distance.png", "Figure 1 - Rate vs distance, and median rate per mile by distance bucket and equipment.")
    figure(doc, C.FIG_DIR / "04_daily_market_signals.png", "Figure 2 - Daily mean market_index and quote_signal (train vs prediction period).")

    doc.add_heading("2. Data-quality issues and how they were handled", 1)
    ta = audit["train_feature_cleaning"]
    table(doc, pd.DataFrame([
        ["Negative weights (sign errors)", f"{ta['weight_negative_abs']} train / {audit['validation_feature_cleaning']['weight_negative_abs']} pred", "Absolute value, flag column"],
        ["Missing weight", f"{ta['weight_missing']} / {audit['validation_feature_cleaning']['weight_missing']}", "Train median (31,496 lb), clip to 5,000-47,500, flag"],
        ["Missing market_index", f"{ta['market_index_missing']} / {audit['validation_feature_cleaning']['market_index_missing']}", "Median of the same date's other loads (features only)"],
        ["Corrupted labels (rate/mile > 1.7x or < 0.6x of peer median)", f"{audit['label_noise_flagged_train_rows']} train rows ({audit['label_noise_share']:.1%})", "Removed from training only. Clean rows lie within 0.79-1.25x, so the gap is unambiguous"],
        ["Unseen cities / lanes", "12% of prediction rows", "No city-id features; geography (lat/lon) is used instead"],
        ["Short-lane distance vs haversine mismatch", "coordinates are approximate", "Checked: distance is consistent within a lane (+/-2%), so it is not repaired"],
        ["Duplicates / invalid dates", "none", "-"],
    ], columns=["Issue", "Rows", "Treatment"]), [2.4, 1.5, 2.6])
    doc.add_paragraph("No prediction row is ever dropped. Every fitted statistic (fill values, label-noise reference medians) comes from training data only.")
    figure(doc, C.FIG_DIR / "03_label_noise.png", "Figure 3 - Label noise: bimodal tails of rate-per-mile relative to the peer median; the share is flat across months.", 6.0)

    doc.add_heading("3. Train / test split and validation approach", 1)
    doc.add_paragraph(
        "Because the prediction set is Nov-Dec 2025 and training ends Oct 2025, a random split would leak market conditions from the "
        "same days into both sides and be optimistic. All model selection therefore uses forward-chaining (expanding window) folds with a "
        "2-month horizon, the same horizon as the real task:"
    )
    bullets(doc, [
        "Temporal CV: train Jan-Apr / test May-Jun; train Jan-Jun / test Jul-Aug; train Jan-Aug / test Sep-Oct (final holdout, closest to the prediction period). "
        "A six-origin rolling variant (monthly steps) was used for tuning decisions.",
        "New-city stress test: groups of cities (8 folds, mimicking the 8 new cities) are removed from training and the model is scored on loads touching them. "
        "A shuffled-in-time version tests geography alone; a forward version (train earlier dates without the cities, test later dates on them) matches the real task best.",
        "Slices reported: equipment, distance bucket, month, clean vs corrupted labels.",
        "Leakage control: all fitting (cleaning statistics, noise flags, day-level effects, models) happens inside each training fold. "
        "Only feature-level daily averages of market_index are computed from the prediction file, and no labels are involved.",
        "Scores are shown on all test rows (the hidden labels probably contain the same ~1.4% corruption) and on label-clean rows. "
        "A random 5-fold result is included only as a negative example.",
        "After selection the model is refit on all 48,000 labelled loads (including Sep-Oct, the most recent data) to predict the 12,000 loads.",
    ])
    figure(doc, C.FIG_DIR / "08_split_design.png", "Figure 4 - Forward-chaining validation design.", 5.8)

    doc.add_heading("4. Model and results", 1)
    doc.add_paragraph(
        "Final model - two stages. Rate per mile is modelled on the log scale. Stage 1 is a LightGBM on distance, equipment, weight and geography "
        "(coordinates, bearing, midpoint, road factor), trained on the target after removing a per-day market effect, so it learns structure that holds "
        "on any date. Stage 2 forecasts the day-level effect for any date as a local level (average of the last 56 training days) plus the stable weekly "
        "component of market_index (slope fitted on training days) plus a small slow-level term (0.10). A direct LightGBM that sees each load's "
        "market_index was the main alternative; it memorises per-day levels that do not carry forward, and it scored worse on forward folds."
    )
    keep = summ[summ["subset"].isin(["all", "clean"])]
    models_order = list(dict.fromkeys(keep["model"]))
    for split in dict.fromkeys(keep["split"]):
        if split.startswith("random"):
            continue
        sub = keep[(keep.split == split)].pivot(index="model", columns="subset", values=["MAE", "MAPE"])
        sub = sub.reindex([m for m in models_order if m in sub.index])
        out = pd.DataFrame({
            "Model": sub.index,
            "MAE (all)": sub[("MAE", "all")].to_numpy(), "MAPE % (all)": sub[("MAPE", "all")].to_numpy(),
            "MAE (clean)": sub[("MAE", "clean")].to_numpy(), "MAPE % (clean)": sub[("MAPE", "clean")].to_numpy(),
        })
        doc.add_paragraph(split, style="Heading 3")
        table(doc, out, [2.9, 0.9, 0.9, 0.9, 0.9])
        if split.startswith("unseen-city, shuffled"):
            doc.add_paragraph(
                "Note: this variant shuffles dates, so test days lie inside the training period. The direct model can then use the "
                "known market level of those days, while the day-effect model forecasts them by persistence as it must do in the real "
                "task. It therefore understates the day-effect model; the forward variant below is the representative test."
            )
    rnd = keep[keep.split.str.startswith("random")]
    if len(rnd):
        r = rnd[rnd.subset == "all"].iloc[0]
        doc.add_paragraph(f"Negative example: a random 5-fold split gives an optimistic MAPE of {r['MAPE']:.2f}% for the direct LightGBM.")
    doc.add_paragraph("Final holdout (train Jan-Aug, predict Sep-Oct), chosen model:", style="Heading 3")
    table(doc, slices[["slice", "n", "MAE", "MAPE", "R2"]].rename(columns={"slice": "Slice", "MAPE": "MAPE %"}), [2.6, 0.8, 0.9, 0.9, 0.8])
    doc.add_paragraph(
        "Rows with corrupted labels cannot be predicted by any model and dominate the gap between 'all' and 'clean' scores."
    )
    figure(doc, C.FIG_DIR / "09_holdout_diagnostics.png", "Figure 5 - Sep-Oct holdout diagnostics for the chosen model.")
    figure(doc, C.FIG_DIR / "10_day_effect_and_importance.png", "Figure 6 - Day-level effect and static-model feature importance.")

    doc.add_heading("5. Fixed December prediction chart (produced by score.py)", 1)
    doc.add_paragraph(
        "Inputs are fixed (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb) and only the date changes. The December market index values "
        "come from the feature columns of the prediction file. The predicted rate stays within about $830-$850, a weekly cycle of roughly +/-1%, "
        "consistent with the lane's history (about 2.2-2.3 USD/mile, $780-$915 per load)."
    )
    figure(doc, C.SCORER_DIR / "candidate_december.png", "Figure 7 - candidate_december.png from score.py.", 6.3)

    doc.add_heading("6. Limitations and next steps", 1)
    bullets(doc, [
        "Ten months of history cannot reveal year-over-year seasonality, so no calendar features were used; the market_index carries the market state.",
        "The day-level forecast relies on persistence plus market_index. A sudden regime break in Nov-Dec (like those seen in the development data) would not be anticipated.",
        "Corrupted labels in the hidden data will inflate any error metric; the model targets the clean central value.",
        "Next: add lane-level history if more data becomes available, and quantile outputs for rate ranges.",
    ])
    doc.add_heading("Reproduce", 2)
    doc.add_paragraph(
        "pip install -r requirements.txt; python -m src.predict (fit + predictions + December file); "
        "python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv"
    )
    out = C.REPORT_DIR / "report.docx"
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
