from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from oxyvision.pipeline import train_and_evaluate
from slides.build_ppt import build_presentation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build full jury package in one command.")
    parser.add_argument("--metadata", required=True, help="CSV metadata file with video_path and spo2.")
    parser.add_argument("--videos-dir", default=".", help="Root dir for relative video paths.")
    parser.add_argument("--out", default="outputs/jury_pack", help="Output directory.")
    parser.add_argument("--window-sec", type=float, default=8.0, help="Sliding window size in seconds.")
    parser.add_argument("--step-sec", type=float, default=2.0, help="Sliding step in seconds.")
    parser.add_argument("--fps-hint", type=float, default=30.0, help="Fallback FPS when FPS is unknown.")
    parser.add_argument("--test-size", type=float, default=0.25, help="Test split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def _make_figures(predictions: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    y_true = predictions["y_true"].to_numpy(dtype=float)
    pred_a1 = predictions["pred_a1"].to_numpy(dtype=float)
    pred_a2 = predictions["pred_a2"].to_numpy(dtype=float)
    lo = float(np.floor(min(y_true.min(), pred_a1.min(), pred_a2.min()) - 1))
    hi = float(np.ceil(max(y_true.max(), pred_a1.max(), pred_a2.max()) + 1))

    plt.figure(figsize=(7, 6))
    plt.scatter(y_true, pred_a1, alpha=0.6, label="A1 sans contraintes")
    plt.scatter(y_true, pred_a2, alpha=0.6, label="A2 avec contraintes")
    plt.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="Ideal")
    plt.xlim(lo, hi)
    plt.ylim(lo, hi)
    plt.xlabel("SpO2 reference")
    plt.ylabel("SpO2 predite")
    plt.title("Reference vs prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "scatter_reference_vs_prediction.png", dpi=180)
    plt.close()

    e1 = pred_a1 - y_true
    e2 = pred_a2 - y_true
    plt.figure(figsize=(8, 4))
    bins = 24
    plt.hist(e1, bins=bins, alpha=0.65, label="Erreur A1")
    plt.hist(e2, bins=bins, alpha=0.65, label="Erreur A2")
    plt.axvline(0.0, color="k", linestyle="--", linewidth=1)
    plt.xlabel("Erreur (prediction - reference)")
    plt.ylabel("Frequence")
    plt.title("Distribution des erreurs")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "error_histograms.png", dpi=180)
    plt.close()

    sorted_df = predictions.sort_values(["group_id", "t_start"]).reset_index(drop=True)
    plt.figure(figsize=(10, 4))
    plt.plot(sorted_df.index, sorted_df["y_true"], linewidth=2, label="Reference")
    plt.plot(sorted_df.index, sorted_df["pred_a1"], alpha=0.85, label="A1 sans contraintes")
    plt.plot(sorted_df.index, sorted_df["pred_a2"], alpha=0.9, label="A2 avec contraintes")
    plt.xlabel("Fenetre test (ordre tri)")
    plt.ylabel("SpO2")
    plt.title("Evolution temporelle des predictions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "temporal_predictions.png", dpi=180)
    plt.close()


def _format_metrics_table(metrics: dict) -> str:
    a1 = metrics["approach1_no_constraints"]
    a2 = metrics["approach2_physio_constraints"]
    return "\n".join(
        [
            "| Metrique | A1 sans contraintes | A2 avec contraintes |",
            "|---|---:|---:|",
            f"| MAE | {a1['mae']:.3f} | {a2['mae']:.3f} |",
            f"| RMSE | {a1['rmse']:.3f} | {a2['rmse']:.3f} |",
            f"| Stabilite (std delta) | {a1['stability_delta_std']:.3f} | {a2['stability_delta_std']:.3f} |",
            f"| Taux within 2 pts | {a1['within_2pts']:.3f} | {a2['within_2pts']:.3f} |",
            f"| Taux within 3 pts | {a1['within_3pts']:.3f} | {a2['within_3pts']:.3f} |",
        ]
    )


def _build_report(summary: dict, out_dir: Path) -> None:
    metrics = summary["metrics"]
    report = [
        "# Jury Pack - Defi 4 OxyVision",
        "",
        "## Resume executif",
        "Prototype complet d'estimation SpO2 sans contact depuis videos faciales RGB avec comparaison de deux approches.",
        "",
        "## Metriques de performance",
        _format_metrics_table(metrics),
        "",
        "## Volumetrie",
        f"- Nombre total de fenetres: {summary['n_windows_total']}",
        f"- Nombre de fenetres train: {summary['n_windows_train']}",
        f"- Nombre de fenetres test: {summary['n_windows_test']}",
        "",
        "## Robustesse extraction",
        f"- Videos en echec extraction: {len(summary.get('failed_videos', []))}",
        "",
        "## Fichiers generes",
        "- `metrics.json`",
        "- `predictions.csv`",
        "- `dataset_windows.csv`",
        "- `model_a1.joblib`",
        "- `model_a2.joblib`",
        "- `figures/scatter_reference_vs_prediction.png`",
        "- `figures/error_histograms.png`",
        "- `figures/temporal_predictions.png`",
        "- `jury_report.md`",
        "- `Defi4_OxyVision_Jury.pptx`",
        "",
    ]
    (out_dir / "jury_report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = train_and_evaluate(
        metadata_csv=args.metadata,
        videos_dir=args.videos_dir,
        out_dir=out_dir,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        fps_hint=args.fps_hint,
        test_size=args.test_size,
        random_state=args.seed,
    )

    predictions = pd.read_csv(out_dir / "predictions.csv")
    figures_dir = out_dir / "figures"
    _make_figures(predictions, figures_dir)

    _build_report(summary=summary, out_dir=out_dir)

    ppt_path = out_dir / "Defi4_OxyVision_Jury.pptx"
    build_presentation(out_path=ppt_path, metrics=summary["metrics"])

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Jury pack generated in: {out_dir}")
    print(f"- Report: {out_dir / 'jury_report.md'}")
    print(f"- Slides: {ppt_path}")
    print(f"- Figures: {figures_dir}")


if __name__ == "__main__":
    main()
