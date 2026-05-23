from __future__ import annotations

from pathlib import Path

from pptx import Presentation


def add_title_slide(prs: Presentation, title: str, subtitle: str) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title
    slide.placeholders[1].text = subtitle


def add_bullet_slide(prs: Presentation, title: str, bullets: list[str]) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    tf = slide.shapes.placeholders[1].text_frame
    tf.clear()
    for i, b in enumerate(bullets):
        if i == 0:
            tf.text = b
        else:
            p = tf.add_paragraph()
            p.text = b


def build_presentation(
    out_path: str | Path = "slides/Defi4_OxyVision.pptx",
    metrics: dict | None = None,
) -> Path:
    prs = Presentation()
    add_title_slide(
        prs,
        "IA-Night Challenge - Defi 4 OxyVision",
        "Estimation sans contact de la SpO2 a partir de videos faciales RGB",
    )
    add_bullet_slide(
        prs,
        "Probleme et enjeu",
        [
            "Mesure SpO2 sans contact",
            "Robustesse au mouvement et a l'eclairage",
            "Cas d'usage: tele-surveillance et depistage rapide",
        ],
    )
    add_bullet_slide(
        prs,
        "Pipeline",
        [
            "Detection visage et ROI front",
            "Extraction rPPG (CHROM) et filtrage bande cardiaque",
            "Features fenetrees puis estimation SpO2",
            "Comparaison A1 (sans contraintes) vs A2 (avec contraintes)",
        ],
    )
    add_bullet_slide(
        prs,
        "Approche 1 - Sans contraintes physiologiques",
        [
            "Regression Random Forest sur features rPPG",
            "Modele purement data-driven",
            "Forte flexibilite mais fluctuations possibles",
        ],
    )
    add_bullet_slide(
        prs,
        "Approche 2 - Avec contraintes physiologiques",
        [
            "Plage plausible SpO2 [80, 100]",
            "Lissage temporel borne",
            "Ponderation par qualite signal (SNR)",
            "Predictions plus stables pour usage medical",
        ],
    )
    if metrics:
        a1 = metrics.get("approach1_no_constraints", {})
        a2 = metrics.get("approach2_physio_constraints", {})
        add_bullet_slide(
            prs,
            "Evaluation quantitative",
            [
                f"MAE A1={a1.get('mae', float('nan')):.3f} | A2={a2.get('mae', float('nan')):.3f}",
                f"RMSE A1={a1.get('rmse', float('nan')):.3f} | A2={a2.get('rmse', float('nan')):.3f}",
                f"Stabilite A1={a1.get('stability_delta_std', float('nan')):.3f} | A2={a2.get('stability_delta_std', float('nan')):.3f}",
                f"Within 2pts A1={a1.get('within_2pts', float('nan')):.3f} | A2={a2.get('within_2pts', float('nan')):.3f}",
            ],
        )
    else:
        add_bullet_slide(
            prs,
            "Evaluation",
            [
                "MAE / RMSE",
                "Stabilite: ecart-type des deltas",
                "Taux de prediction dans +-2 points SpO2",
            ],
        )
    add_bullet_slide(
        prs,
        "Demonstration",
        [
            "Notebook executable pour demo rapide",
            "Script d'inference sur nouvelle video",
            "Exports CSV/JSON pour jury et visualisation",
        ],
    )
    add_bullet_slide(
        prs,
        "Roadmap",
        [
            "Fusion multi-ROI et modeles sequence",
            "Calibration inter-sujets",
            "Validation clinique et compliance",
        ],
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    return out


if __name__ == "__main__":
    output = build_presentation()
    print(f"Presentation generated: {output}")
