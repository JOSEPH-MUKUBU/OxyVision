# IA-Night Challenge - Defi 4 OxyVision

## Slide 1 - Titre
- Estimation sans contact de la SpO2 a partir de videos faciales RGB
- Equipe challenger
- Objectif: prototype creatif, robuste et exploitable

## Slide 2 - Probleme et enjeu
- Mesure SpO2 non invasive sans capteur de doigt
- Besoin de robustesse face au mouvement, eclairage, bruit video
- Application: tele-surveillance et triage rapide

## Slide 3 - Pipeline proposee
- Detection visage
- Extraction ROI front
- Construction signal rPPG (CHROM)
- Filtrage bande cardiaque
- Features fenetrees
- Estimation SpO2 avec 2 approches comparees

## Slide 4 - Approche 1 (sans contraintes)
- Regression purement data-driven
- Random Forest sur features rPPG
- Avantage: flexible, capte des non-linearites
- Limite: fluctuations parfois non physiologiques

## Slide 5 - Approche 2 (avec contraintes physiologiques)
- Base regressif + contraintes post-prediction
- Plage plausible SpO2 [80, 100]
- Lissage temporel borne
- Ajustement selon qualite du signal (SNR)

## Slide 6 - Resultats quantitatifs
- MAE / RMSE
- Stabilite temporelle (std des deltas)
- Taux dans +-2 points SpO2
- Conclusion typique: A2 plus stable et plus fiable medicalement

## Slide 7 - Demonstration notebook
- Notebook executable (synthetique + pipeline reel)
- Visualisations: signal rPPG, evolution predictions A1/A2
- Script inference sur nouvelle video

## Slide 8 - Roadmap
- Calibration par sujet
- Fusion multi-ROI (front + joues)
- Apprentissage sequence (LSTM/Transformer)
- Validation clinique et contraintes reglementaires
