"""
Model Monitoring Pipeline - UCI Bike Sharing (Evidently AI 0.7.x)

Input  : model, data referensi (2011), data periode baru (2012 per bulan)
Output : report HTML per periode (drift + performa), ringkasan metrik (CSV),
         log alert (alerts.log / alerts.csv) dan dashboard HTML.

Contoh pemakaian:
    python monitoring_pipeline.py --data hour.csv --out outputs
    python monitoring_pipeline.py --data hour.csv --out outputs --months 5 6
    python monitoring_pipeline.py --data hour.csv --out outputs_seasonal --reference-mode same_month
"""
from __future__ import annotations

import argparse
import warnings
import base64
import io
import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore", message="R^2 score is not well-defined")  # bin kecil di plot Evidently

from evidently import DataDefinition, Dataset, Regression, Report
from evidently.metrics import DuplicatedRowCount, DatasetMissingValueCount
from evidently.presets import DataDriftPreset, RegressionPreset

# --------------------------------------------------------------------------
# Konfigurasi
# --------------------------------------------------------------------------
NUM_FEATURES = ["temp", "atemp", "hum", "windspeed"]
CAT_FEATURES = ["season", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "cnt"
PRED = "prediction"
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


@dataclass
class MonitoringConfig:
    # Rule 1: proporsi fitur drift (default Evidently untuk dataset drift = 0.5)
    drift_share_threshold: float = 0.5
    # Rule 2: MAE periode baru dibanding baseline (validasi 2011)
    mae_warning_ratio: float = 1.5     # naik >50%  -> WARNING
    mae_critical_ratio: float = 3.0    # naik >200% -> CRITICAL
    # Rule 3: bias (rata-rata error / rata-rata cnt aktual); positif = model underprediksi
    bias_threshold: float = 0.25
    # Rule 4: MAE naik 3 periode berturut-turut (tren memburuk)
    trend_periods: int = 3
    random_state: int = 42


# --------------------------------------------------------------------------
# Data & model
# --------------------------------------------------------------------------
def load_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["dteday"] = pd.to_datetime(df["dteday"])
    return df


def split_reference_production(df: pd.DataFrame):
    ref = df[df["yr"] == 0].copy()
    prod = df[df["yr"] == 1].copy()
    periods = {m: prod[prod["mnth"] == m].copy() for m in range(1, 13)}
    return ref, periods


def train_baseline_model(ref: pd.DataFrame, cfg: MonitoringConfig):
    """Latih model pada 2011. Validasi = 20% HARI (group split by tanggal) agar jam-jam
    pada hari yang sama tidak bocor antara train dan validasi."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=cfg.random_state)
    tr_idx, va_idx = next(gss.split(ref, groups=ref["dteday"]))
    train, valid = ref.iloc[tr_idx].copy(), ref.iloc[va_idx].copy()
    model = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=cfg.random_state
    )
    model.fit(train[FEATURES], train[TARGET])
    valid[PRED] = model.predict(valid[FEATURES])
    baseline = {
        "MAE": float(mean_absolute_error(valid[TARGET], valid[PRED])),
        "RMSE": float(np.sqrt(mean_squared_error(valid[TARGET], valid[PRED]))),
        "n_train": len(train),
        "n_valid": len(valid),
    }
    return model, train, valid, baseline


# --------------------------------------------------------------------------
# Evidently
# --------------------------------------------------------------------------
def _definition(with_target: bool) -> DataDefinition:
    kw = dict(numerical_columns=NUM_FEATURES, categorical_columns=CAT_FEATURES)
    if with_target:
        kw["numerical_columns"] = NUM_FEATURES + [TARGET, PRED]
        kw["regression"] = [Regression(target=TARGET, prediction=PRED)]
    return DataDefinition(**kw)


def _to_dataset(df: pd.DataFrame, with_target: bool) -> Dataset:
    cols = FEATURES + ([TARGET, PRED] if with_target else [])
    return Dataset.from_pandas(df[cols].reset_index(drop=True), data_definition=_definition(with_target))


def _is_drifted(score: float, method: str, threshold: float) -> bool:
    # Uji berbasis p-value (K-S, chi-square, ...): drift jika p < threshold.
    # Uji berbasis jarak (Wasserstein, Jensen-Shannon, ...): drift jika jarak > threshold.
    if "p_value" in method.lower():
        return score < threshold
    return score > threshold


def run_drift_report(ref: pd.DataFrame, cur: pd.DataFrame, cfg: MonitoringConfig):
    """Data Drift report: fitur (tanpa target) + kualitas data. Menghasilkan snapshot & ringkasan."""
    report = Report(
        [
            DataDriftPreset(columns=FEATURES, drift_share=cfg.drift_share_threshold),
            DatasetMissingValueCount(),
            DuplicatedRowCount(),
        ]
    )
    snap = report.run(_to_dataset(cur, False), _to_dataset(ref, False))
    out = {"features": {}}
    for m in snap.dict()["metrics"]:
        name, val, conf = m["metric_name"], m["value"], m.get("config", {})
        if name.startswith("DriftedColumnsCount"):
            out["n_drifted"], out["drift_share"] = int(val["count"]), float(val["share"])
        elif name.startswith("ValueDrift"):
            col, method, thr = conf["column"], conf["method"], conf["threshold"]
            out["features"][col] = {
                "score": float(val), "method": method, "threshold": thr,
                "drifted": _is_drifted(float(val), method, thr),
            }
        elif name.startswith("DatasetMissingValueCount"):
            out["missing_cells"] = int(val["count"])
        elif name.startswith("DuplicatedRowCount"):
            out["duplicate_rows"] = int(val["count"] if isinstance(val, dict) else val)
    out["n_features"] = len(out["features"])
    out["drifted_features"] = [c for c, v in out["features"].items() if v["drifted"]]
    # kualitas data tambahan: share baris dengan nilai numerik di luar rentang referensi
    oor = np.zeros(len(cur), dtype=bool)
    for c in NUM_FEATURES:
        oor |= ((cur[c] < ref[c].min()) | (cur[c] > ref[c].max())).to_numpy()
    out["out_of_range_share"] = float(oor.mean())
    return snap, out


def run_performance_report(ref_valid: pd.DataFrame, cur: pd.DataFrame):
    """Regression performance report: periode baru vs data validasi 2011 (prediksi out-of-sample).
    Target & prediksi juga dicek drift-nya (target drift / prediction drift)."""
    from evidently.metrics import ValueDrift
    report = Report([RegressionPreset(), ValueDrift(column=TARGET), ValueDrift(column=PRED)])
    snap = report.run(_to_dataset(cur, True), _to_dataset(ref_valid, True))
    out = {}
    for m in snap.dict()["metrics"]:
        name, val = m["metric_name"], m["value"]
        if name.startswith("MAE("):
            out["MAE"] = float(val["mean"])
        elif name.startswith("RMSE("):
            out["RMSE"] = float(val)
        elif name.startswith("MAPE("):
            out["MAPE_pct"] = float(val["mean"])
        elif name.startswith("MeanError("):
            out["mean_error"] = float(val["mean"])  # Evidently: error = prediksi - aktual
        elif name.startswith("R2Score("):
            out["R2"] = float(val)
        elif name.startswith("ValueDrift(column=cnt"):
            out["target_drift_score"] = float(val)
        elif name.startswith("ValueDrift(column=prediction"):
            out["prediction_drift_score"] = float(val)
    return snap, out


# --------------------------------------------------------------------------
# Alert
# --------------------------------------------------------------------------
def evaluate_alerts(period: str, row: dict, baseline: dict, cfg: MonitoringConfig,
                    history: list[dict]) -> list[dict]:
    alerts = []
    ratio = row["MAE"] / baseline["MAE"]
    bias = -row["mean_error"] / max(row["mean_actual"], 1e-9)  # >0: underprediksi

    if row["drift_share"] >= cfg.drift_share_threshold:
        alerts.append(dict(period=period, rule="R1_DATA_DRIFT", severity="WARNING",
            message=f"{row['n_drifted']}/{row['n_features']} fitur drift ({row['drift_share']:.0%}) "
                    f">= {cfg.drift_share_threshold:.0%}: {', '.join(row['drifted_features'])}"))
    if ratio >= cfg.mae_warning_ratio:
        sev = "CRITICAL" if ratio >= cfg.mae_critical_ratio else "WARNING"
        alerts.append(dict(period=period, rule="R2_MAE_DEGRADATION", severity=sev,
            message=f"MAE {row['MAE']:.1f} = {ratio:.1f}x baseline ({baseline['MAE']:.1f}); "
                    f"batas WARNING {cfg.mae_warning_ratio}x, CRITICAL {cfg.mae_critical_ratio}x"))
    if abs(bias) >= cfg.bias_threshold:
        arah = "UNDERPREDIKSI" if bias > 0 else "OVERPREDIKSI"
        alerts.append(dict(period=period, rule="R3_BIAS", severity="WARNING",
            message=f"Bias sistematis {arah}: rata-rata error {abs(bias):.0%} dari rata-rata cnt aktual "
                    f"(batas {cfg.bias_threshold:.0%})"))
    k = cfg.trend_periods
    maes = [h["MAE"] for h in history] + [row["MAE"]]
    if len(maes) > k and all(maes[-i] > maes[-i - 1] for i in range(1, k + 1)):
        alerts.append(dict(period=period, rule="R4_MAE_TREND", severity="INFO",
            message=f"MAE naik {k} periode berturut-turut ({' -> '.join(f'{x:.0f}' for x in maes[-k - 1:])})"))
    return alerts


def diagnose(row: dict, cfg: MonitoringConfig, baseline: dict) -> str:
    drift = row["drift_share"] >= cfg.drift_share_threshold
    perf = row["MAE"] / baseline["MAE"] >= cfg.mae_warning_ratio
    if drift and perf:
        return "Data drift + performa turun (concept drift mungkin ikut berperan)"
    if perf:
        return "Performa turun tanpa data drift (indikasi concept drift)"
    if drift:
        return "Data drift tanpa penurunan performa (drift tidak berbahaya)"
    return "Stabil"


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def setup_logger(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("monitoring")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(out_dir / "alerts.log", mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def monitor_period(model, ref, ref_valid, cur, month, baseline, cfg, out_dir, history,
                   reference_mode="full_year"):
    """Satu siklus monitoring untuk 1 periode: prediksi -> drift -> performa -> alert."""
    label = f"2012-{month:02d}"
    cur = cur.copy()
    cur[PRED] = model.predict(cur[FEATURES])
    drift_ref = ref if reference_mode == "full_year" else ref[ref["mnth"] == month]

    d_snap, d = run_drift_report(drift_ref, cur, cfg)
    p_snap, p = run_performance_report(ref_valid, cur)
    d_snap.save_html(str(out_dir / "reports" / f"drift_{label}.html"))
    p_snap.save_html(str(out_dir / "reports" / f"performance_{label}.html"))

    row = {
        "period": label, "month": month, "n_rows": len(cur),
        "n_features": d["n_features"], "n_drifted": d["n_drifted"], "drift_share": d["drift_share"],
        "drifted_features": d["drifted_features"],
        "missing_cells": d["missing_cells"], "duplicate_rows": d["duplicate_rows"],
        "out_of_range_share": d["out_of_range_share"],
        "MAE": p["MAE"], "RMSE": p["RMSE"], "MAPE_pct": p["MAPE_pct"], "R2": p["R2"],
        "mean_error": p["mean_error"], "mean_actual": float(cur[TARGET].mean()),
        "target_drift_score": p["target_drift_score"], "prediction_drift_score": p["prediction_drift_score"],
        "mae_ratio": p["MAE"] / baseline["MAE"],
        "feature_scores": {c: v["score"] for c, v in d["features"].items()},
        "feature_methods": {c: v["method"] for c, v in d["features"].items()},
    }
    alerts = evaluate_alerts(label, row, baseline, cfg, history)
    row["diagnosis"] = diagnose(row, cfg, baseline)
    row["alert_rules"] = [a["rule"] for a in alerts]
    row["max_severity"] = max((a["severity"] for a in alerts),
                              key=["INFO", "WARNING", "CRITICAL"].index, default="OK")
    return row, alerts


def run_pipeline(data_path, out_dir="outputs", months=None, cfg: MonitoringConfig | None = None,
                 reference_mode="full_year", model_path=None):
    """Jalankan pipeline untuk satu/lebih periode. Bisa dipanggil berulang."""
    cfg = cfg or MonitoringConfig()
    out_dir = Path(out_dir)
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)
    log = setup_logger(out_dir)

    df = load_data(data_path)
    ref, periods = split_reference_production(df)
    model, _, valid, baseline = train_baseline_model(ref, cfg) if not (model_path and Path(model_path).exists()) \
        else (joblib.load(model_path), None, None, None)
    if baseline is None:  # model dari disk: hitung ulang baseline di validasi yang sama
        _, _, valid, baseline = train_baseline_model(ref, cfg)
    elif model_path:
        joblib.dump(model, model_path)

    log.info(f"Baseline (validasi 2011): MAE={baseline['MAE']:.2f}  RMSE={baseline['RMSE']:.2f} "
             f"| reference_mode={reference_mode}")
    log.info(f"Aturan alert: drift_share>={cfg.drift_share_threshold} | MAE>={cfg.mae_warning_ratio}x (WARN) / "
             f"{cfg.mae_critical_ratio}x (CRIT) | |bias|>={cfg.bias_threshold} | trend {cfg.trend_periods} periode")

    rows, all_alerts = [], []
    for m in (months or sorted(periods)):
        row, alerts = monitor_period(model, ref, valid, periods[m], m, baseline, cfg, out_dir, rows, reference_mode)
        rows.append(row)
        all_alerts += alerts
        log.info(f"[{row['period']}] drift {row['n_drifted']}/{row['n_features']} ({row['drift_share']:.0%}) | "
                 f"MAE {row['MAE']:.1f} ({row['mae_ratio']:.1f}x) | R2 {row['R2']:.2f} | {row['diagnosis']}")
        for a in alerts:
            lvl = logging.ERROR if a["severity"] == "CRITICAL" else logging.WARNING if a["severity"] == "WARNING" else logging.INFO
            log.log(lvl, f"   ALERT {a['rule']} [{a['severity']}] {a['message']}")

    summary = pd.DataFrame(rows)
    alerts_df = pd.DataFrame(all_alerts, columns=["period", "rule", "severity", "message"])
    summary.drop(columns=["feature_scores", "feature_methods"]).to_csv(out_dir / "summary_metrics.csv", index=False)
    alerts_df.to_csv(out_dir / "alerts.csv", index=False)
    (out_dir / "feature_drift_scores.json").write_text(
        json.dumps({r["period"]: r["feature_scores"] for r in rows}, indent=1))
    (out_dir / "config.json").write_text(json.dumps({"baseline": baseline, "config": asdict(cfg),
                                                     "reference_mode": reference_mode}, indent=1))
    build_dashboard(summary, alerts_df, baseline, cfg, out_dir / "dashboard.html")
    log.info(f"Selesai. Output di: {out_dir.resolve()}")
    return summary, alerts_df, baseline


# --------------------------------------------------------------------------
# Dashboard (HTML mandiri)
# --------------------------------------------------------------------------
def _fig_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def make_dashboard_figures(summary: pd.DataFrame, baseline: dict, cfg: MonitoringConfig) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = summary["month"].to_numpy()
    labels = [MONTH_NAMES[m - 1] for m in x]
    sev_color = {"CRITICAL": "#d62728", "WARNING": "#ff9f1c", "INFO": "#4c78a8", "OK": "#2ca02c"}
    figs = {}

    # 1. Drift
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(labels, summary["n_drifted"], color="#4c78a8")
    ax.axhline(cfg.drift_share_threshold * summary["n_features"].iloc[0], color="#d62728", ls="--",
               label=f"Threshold alert ({cfg.drift_share_threshold:.0%} fitur)")
    for i, r in summary.iterrows():
        if "R1_DATA_DRIFT" in r["alert_rules"]:
            ax.plot(i, r["n_drifted"] + 0.3, "v", color="#d62728")
    ax.set_ylabel("Jumlah fitur drift"); ax.set_title("Tren jumlah fitur drift per periode (▼ = alert R1)")
    ax.legend(); figs["drift"] = _fig_b64(fig)

    # 2. Performa
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(labels, summary["MAE"], "o-", color="#4c78a8", label="MAE")
    ax.plot(labels, summary["RMSE"], "s--", color="#8c6bb1", label="RMSE")
    ax.axhline(baseline["MAE"], color="#2ca02c", ls=":", label=f"Baseline MAE ({baseline['MAE']:.1f})")
    ax.axhline(baseline["MAE"] * cfg.mae_warning_ratio, color="#ff9f1c", ls="--", label=f"WARNING ({cfg.mae_warning_ratio}x)")
    ax.axhline(baseline["MAE"] * cfg.mae_critical_ratio, color="#d62728", ls="--", label=f"CRITICAL ({cfg.mae_critical_ratio}x)")
    for i, r in summary.iterrows():
        ax.plot(i, r["MAE"], "o", ms=11, mfc="none", mec=sev_color[r["max_severity"]], mew=2)
    ax.set_ylabel("Error (jumlah sewa/jam)"); ax.set_title("Performa model per periode vs baseline")
    ax.legend(ncol=3, fontsize=8); figs["perf"] = _fig_b64(fig)

    # 3. Aktual vs prediksi
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(labels, summary["mean_actual"], "o-", color="#2ca02c", label="Rata-rata cnt aktual")
    ax.plot(labels, summary["mean_actual"] + summary["mean_error"], "o-", color="#d62728", label="Rata-rata cnt prediksi")
    ax.set_ylabel("cnt / jam"); ax.set_title("Bias model: prediksi vs aktual (indikasi concept drift)")
    ax.legend(); figs["bias"] = _fig_b64(fig)

    # 4. Heatmap drift per fitur
    scores = pd.DataFrame({r["period"]: r["feature_scores"] for _, r in summary.iterrows()}) if "feature_scores" in summary else None
    if scores is not None:
        fig, ax = plt.subplots(figsize=(9, 4))
        im = ax.imshow(scores.clip(upper=1).to_numpy(), aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
        ax.set_yticks(range(len(scores.index))); ax.set_yticklabels(scores.index)
        ax.set_title("Skor drift per fitur (lebih gelap = lebih jauh dari 2011)")
        fig.colorbar(im, ax=ax); figs["heat"] = _fig_b64(fig)

    # 5. Kualitas data
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.bar(labels, summary["out_of_range_share"] * 100, color="#8c6bb1")
    ax.set_ylabel("% baris di luar rentang 2011")
    ax.set_title(f"Kualitas data: missing={int(summary['missing_cells'].sum())}, "
                 f"duplikat={int(summary['duplicate_rows'].sum())} (seluruh periode)")
    figs["quality"] = _fig_b64(fig)
    return figs


def build_dashboard(summary, alerts_df, baseline, cfg, path):
    # feature_scores tersedia hanya saat dipanggil dari pipeline; pastikan kolom ada
    figs = make_dashboard_figures(summary, baseline, cfg)
    sev_cls = {"CRITICAL": "crit", "WARNING": "warn", "INFO": "info", "OK": "ok"}
    trs = ""
    for _, r in summary.iterrows():
        trs += (f"<tr class='{sev_cls[r['max_severity']]}'><td>{r['period']}</td><td>{r['n_drifted']}/{r['n_features']}</td>"
                f"<td>{r['drift_share']:.0%}</td><td>{r['MAE']:.1f}</td><td>{r['mae_ratio']:.1f}x</td>"
                f"<td>{r['R2']:.2f}</td><td>{r['max_severity']}</td><td>{r['diagnosis']}</td>"
                f"<td><a href='reports/drift_{r['period']}.html'>drift</a> · "
                f"<a href='reports/performance_{r['period']}.html'>performa</a></td></tr>")
    ats = "".join(f"<tr class='{sev_cls[a.severity]}'><td>{a.period}</td><td>{a.rule}</td><td>{a.severity}</td>"
                  f"<td>{a.message}</td></tr>" for a in alerts_df.itertuples())
    n_alert = summary["alert_rules"].map(len).gt(0).sum()
    img = lambda k: f"<img src='data:image/png;base64,{figs[k]}'/>" if k in figs else ""
    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>Dashboard Monitoring - Bike Sharing</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:24px auto;color:#222}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0 24px}}td,th{{border:1px solid #ddd;padding:5px 8px}}
th{{background:#f0f2f6}}.crit{{background:#fde2e2}}.warn{{background:#fff1d6}}.info{{background:#e6effa}}.ok{{background:#e4f5e4}}
img{{max-width:100%}}.kpi{{display:flex;gap:12px}}.kpi div{{flex:1;background:#f0f2f6;padding:10px;border-radius:8px}}
.kpi b{{font-size:22px;display:block}}</style></head><body>
<h2>Dashboard Monitoring Model - Bike Sharing 2012</h2>
<div class='kpi'><div>Baseline MAE (validasi 2011)<b>{baseline['MAE']:.1f}</b></div>
<div>Periode dipantau<b>{len(summary)}</b></div><div>Periode memicu alert<b>{n_alert}</b></div>
<div>Rata-rata fitur drift<b>{summary['drift_share'].mean():.0%}</b></div>
<div>Rata-rata MAE / baseline<b>{summary['mae_ratio'].mean():.1f}x</b></div></div>
<h3>Ringkasan per periode</h3><table><tr><th>Periode</th><th>Fitur drift</th><th>Share</th><th>MAE</th><th>vs baseline</th>
<th>R²</th><th>Severity</th><th>Diagnosis</th><th>Report Evidently</th></tr>{trs}</table>
<h3>Drift</h3>{img('drift')}{img('heat')}<h3>Performa model</h3>{img('perf')}{img('bias')}
<h3>Kualitas data</h3>{img('quality')}<h3>Log alert</h3>
<table><tr><th>Periode</th><th>Aturan</th><th>Severity</th><th>Alasan</th></tr>{ats}</table></body></html>"""
    Path(path).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pipeline monitoring model dengan Evidently")
    ap.add_argument("--data", default="hour.csv")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--months", type=int, nargs="*", help="subset bulan 2012 (1-12); default semua")
    ap.add_argument("--reference-mode", choices=["full_year", "same_month"], default="full_year")
    ap.add_argument("--model-path", default=None, help="simpan/muat model (joblib)")
    a = ap.parse_args()
    run_pipeline(a.data, a.out, a.months, reference_mode=a.reference_mode, model_path=a.model_path)
