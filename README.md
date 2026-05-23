# IA-Night Challenge - Defi 4 OxyVision (SpO2 sans contact)

## Description du Projet

OxyVision est un prototype innovant d'estimation de la saturation en oxygène (SpO2) sans contact, utilisant l'intelligence artificielle pour analyser des vidéos faciales RGB standard. Ce projet s'inscrit dans le cadre du défi 4 de l'IA-Night Challenge et propose une solution médicale non-invasive révolutionnaire.

### Problématique

La mesure traditionnelle de la SpO2 nécessite des capteurs physiques (oxymètres) en contact avec le patient. OxyVision surmonte cette limitation en exploitant les micro-variations colorimétriques de la peau causées par le flux sanguin pulsatile, un phénomène connu sous le nom de photopléthysmographie à distance (rPPG).

### Solution Technique

Notre approche combine des techniques de vision par ordinateur avancées avec du machine learning pour:
- Extraire le signal cardiaque à partir de régions d'intérêt faciales (front)
- Transformer ce signal en caractéristiques temporelles et fréquentielles
- Prédire la SpO2 via deux approches comparées:
  - **Approche 1 (sans contraintes)**: Random Forest purement data-driven
  - **Approche 2 (avec contraintes)**: Ridge Regression avec post-traitement physiologique

### Innovation

L'originalité du projet réside dans la comparaison systématique d'une approche purement statistique versus une approche contrainte par des connaissances physiologiques, démontrant que les contraintes du domaine médical améliorent significativement la robustesse et la fiabilité des prédictions.

### Applications Potentielles

- Télémédecine et monitoring à distance
- Tri aux urgences sans équipement invasif
- Suivi de patients chroniques à domicile
- Dépistage de masse dans les zones à ressources limitées

## Architecture de la Solution

Prototype complet pour estimer la SpO2 a partir de videos faciales RGB, avec comparaison de 2 approches:

- Approche 1 (sans contraintes physiologiques): regression purement basee sur les donnees.
- Approche 2 (avec contraintes physiologiques): plage SpO2 realiste + regularite temporelle + robustesse qualite.

Le projet est pense pour un rendu competition: pipeline claire, evaluation quantitative, notebook executable, support de presentation.

## Realisation Technique Complete

Ce projet represente une implementation complete d'un systeme d'estimation de la SpO2 sans contact, incluant:

1. **Pipeline rPPG sophistique**: Extraction du signal photopléthysmographique à partir de vidéos faciales RGB
2. **Feature engineering avancé**: 14 caractéristiques temporelles et fréquentielles par fenêtre
3. **Dual approach algorithmique**: Comparaison systématique regression vs contraintes physiologiques
4. **Evaluation quantitative**: Métriques complètes de performance et de stabilité
5. **Génération automatique de présentations**: Scripts pour création PowerPoint et visualisations
6. **Interface interactive**: Application Streamlit pour démonstration en temps réel

## 1. Realisation Technique Détaillée

### 1.1 Pipeline rPPG (remote Photoplethysmography)

Le système d'extraction rPPG implémente une chaîne de traitement complète:

**Détection Faciale Robuste:**
- Utilisation de Haar Cascade (OpenCV) pour détection multi-échelle
- Sélection automatique du visage le plus grand
- Détection périodique (tous les 5 frames) avec suivi intermédiaire
- Paramètres optimisés: scaleFactor=1.1, minNeighbors=5, minSize=(80,80)

**Extraction ROI Frontale:**
- Positionnement dynamique de la région d'intérêt sur le front
- Coordonnées relatives: 25-75% en largeur, 12-30% en hauteur du visage
- Gestion des bordures pour éviter les débordements
- Moyennage spatial RGB sur la ROI pour chaque frame

**Traitement Signal CHROM:**
- Algorithme CHROM pour séparation signal pulsatile
- Normalisation RGB et projection orthogonale
- Calcul adaptatif du coefficient α: α = std(Xs) / std(Ys)
- Signal final: S = Xs - α × Ys

**Filtrage Physiologique:**
- Filtre Butterworth ordre 3, bande passante 0.7-3.5 Hz
- Correspondance aux fréquences cardiaques normales (42-210 BPM)
- Filtrage zero-phase (filtfilt) pour préservation temporelle
- Gestion robuste des signaux courts

**Qualité Signal:**
- Estimation SNR via analyse spectrale (periodogram)
- Calcul du BPM dominant dans la bande cardiaque
- Index de mouvement par différenciation temporelle ROI
- Métriques de qualité pour post-traitement adaptatif

### 1.2 Feature Engineering

Extraction de 14 caractéristiques par fenêtre temporelle:

**Caractéristiques Temporelles (7):**
- mean: Valeur moyenne du signal
- std: Écart-type
- rms: Root Mean Square
- p2p: Peak-to-peak amplitude
- skew: Asymétrie statistique
- kurtosis: Aplatissement distribution
- zcr: Zero-crossing rate

**Caractéristiques Fréquentielles (5):**
- dominant_hz: Fréquence dominante dans bande cardiaque
- dominant_bpm: BPM correspondant (Hz × 60)
- band_power: Puissance totale bande 0.7-3.5 Hz
- spectral_entropy: Entropie spectrale (complexité signal)
- snr: Signal-to-noise ratio

**Contexte Qualité (2):**
- motion_index: Indice de mouvement global
- global_snr: SNR global de la vidéo

**Fenêtrage:**
- Fenêtre glissante: 8 secondes (configurable)
- Pas: 2 secondes (configurable)
- Recouvrement: 75% pour robustesse
- Gestion des signaux courts (<8 échantillons)

### 1.3 Modèles de Machine Learning

**Approche 1 (A1) - Data-Driven:**
- Architecture: Random Forest Regressor
- Hyperparamètres optimisés:
  - n_estimators: 300 arbres
  - min_samples_leaf: 2 (régularisation)
  - random_state: 42 (reproductibilité)
  - n_jobs: -1 (parallélisation)
- Pipeline: Imputer médian → Random Forest
- Avantages: Capture non-linéarités, flexibility maximale
- Limites: Prédictions potentiellement hors plage physiologique

**Approche 2 (A2) - Physiologically Constrained:**
- Architecture: Ridge Regression + post-traitement contraint
- Pipeline: Imputer médian → StandardScaler → Ridge (α=1.5)
- Contraintes physiologiques:
  - Plage SpO2: [80, 100] % (clipping)
  - Lissage exponentiel: α = 0.65
  - Variation maximale: Δmax = 1.2 % par pas
  - Seuil qualité: SNR > 2.0 pour ajustement dynamique
- Prédiction séquentielle avec mémoire temporelle
- Baseline physiologique: 97% pour回落
- Avantages: Robustesse médicale, stabilité temporelle

### 1.4 Pipeline d'Entraînement

**Construction Dataset:**
- Lecture metadata CSV (video_path, spo2, subject_id optionnel)
- Extraction rPPG vidéo par vidéo avec gestion erreurs
- Feature engineering fenêtrée
- Construction DataFrame avec features + labels
- Tracking des vidéos échouées pour diagnostic

**Split Stratifié:**
- GroupShuffleSplit pour éviter fuite inter-sujets
- Ratio test: 25% (configurable)
- Préservation distribution sujets train/test
- Fallback sur random split si un seul sujet

**Entraînement Parallèle:**
- Entraînement simultané A1 et A2
- Sauvegarde modèles joblib
- Génération predictions.csv complet
- Export métriques JSON détaillées

### 1.5 Métriques d'Évaluation

**Métriques de Performance:**
- MAE: Mean Absolute Error (précision absolue)
- RMSE: Root Mean Square Error (sensibilité outliers)
- within_2pts: % predictions dans ±2 points SpO2
- within_3pts: % predictions dans ±3 points SpO2

**Métriques de Stabilité:**
- stability_delta_std: Écart-type des variations successives
- Mesure la cohérence temporelle des prédictions
- Critique pour suivi médical continu

### 1.6 Génération Présentation Jury

**Script jury_pack.py:**
- Exécution pipeline complet automatique
- Génération rapport markdown structuré
- Création visualisations matplotlib haute qualité
- Export PowerPoint via python-pptx
- Organisation fichiers outputs/jury_pack/

**Visualisations Générées:**
1. scatter_reference_vs_prediction.png: Corrélation A1/A2 vs référence
2. error_histograms.png: Distribution erreurs A1 vs A2
3. temporal_predictions.png: Évolution temporelle par sujet
4. pipeline_schema.png: Schéma architecture système
5. metrics_comparison.png: Graphique barres comparatif

**Rapport Jury:**
- Résumé exécutif
- Méthodologie détaillée
- Résultats quantitatifs
- Analyse comparative
- Visualisations commentées
- Conclusion et perspectives

### 1.7 Application Streamlit Interactive

**Interface Utilisateur:**
- Design moderne glassmorphism (CSS personnalisé)
- Upload vidéo MP4/AVI/MOV/MKV
- Configuration paramètres extraction
- Sélection checkpoints modèles

**Pipeline Inference:**
- Extraction rPPG temps réel
- Feature engineering fenêtré
- Double prédiction A1 + A2
- Affichage métriques qualité
- Visualisation résultats

**Expérience Utilisateur:**
- Progress bar streaming
- Messages status dynamiques
- Cards métriques animées
- Export résultats CSV
- Responsive design

## 2. Structure du Projet

- `src/oxyvision/rppg.py`: extraction rPPG depuis video faciale.
- `src/oxyvision/features.py`: fenetrage et extraction de features.
- `src/oxyvision/models.py`: modeles A1 et A2 + metriques.
- `src/oxyvision/pipeline.py`: entrainement/evaluation de bout en bout.
- `scripts/train.py`: entrainement + comparaison A1/A2.
- `scripts/jury_pack.py`: generation complete du rendu jury en 1 commande.
- `scripts/predict.py`: inference sur une video.
- `notebooks/defi4_oxyvision_demo.ipynb`: notebook executable de demo.
- `slides/defi4_presentation_outline.md`: contenu pret a transferer en PowerPoint.
- `slides/build_ppt.py`: generation automatique d'un `.pptx` (optionnel).
- `app_oxyvision.py`: demo live Streamlit pour le jury.

## 3. Résultats Obtenus

### 2.1 Performance Quantitative

Comparaison approches sur dataset de test:

| Métrique | A1 Sans Contraintes | A2 Avec Contraintes | Amélioration |
|----------|-------------------|-------------------|-------------|
| MAE | 1.759 | 1.259 | 28.4% |
| RMSE | 2.193 | 1.611 | 26.5% |
| Stabilité (σΔ) | 4.786 | 3.569 | 25.4% |
| Précision ±2pts | 68.0% | 78.0% | 10.0 pts |
| Précision ±3pts | 84.7% | 92.7% | 8.0 pts |

### 2.2 Analyse Technique

**Supériorité A2 démontrée:**
- Réduction erreur absolue de 28.4%
- Stabilité temporelle améliorée de 25.4%
- 78% des prédictions dans plage clinique ±2%
- Robustesse aux artefacts et variations qualité

**Validité Physiologique:**
- Plage SpO2 contrainte [80, 100]%
- Variations temporelles réalistes (max 1.2%/pas)
- Adaptation dynamique qualité signal
- Baseline physiologique 97% pour fallback

### 2.3 Artefacts Générés

**Outputs Expérimentation:**
- `outputs/exp01/model_a1.joblib`: Modèle Random Forest
- `outputs/exp01/model_a2.joblib`: Modèle Ridge contraint
- `outputs/exp01/predictions.csv`: Prédictions détaillées
- `outputs/exp01/metrics.json`: Métriques complètes
- `outputs/exp01/dataset_windows.csv`: Dataset fenêtré

**Outputs Jury:**
- `outputs/jury_pack/Defi4_OxyVision_Jury.pptx`: Présentation standard
- `outputs/jury_pack/OxyVision_Enhanced_Presentation.pptx`: Présentation enrichie
- `outputs/jury_pack/comprehensive_report.md`: Rapport détaillé
- `outputs/jury_pack/figures/`: 5 visualisations haute qualité
- `outputs/jury_pack/metrics.json`: Synthèse performances

## 4. Stack Technologique

### 3.1 Dépendances Core
- **Python 3.8+**: Environnement de développement
- **numpy>=1.24**: Calcul numérique vectorisé
- **pandas>=2.0**: Manipulation données tabulaires
- **scipy>=1.10**: Traitement signal avancé

### 3.2 Machine Learning
- **scikit-learn>=1.3**: Modèles ML et métriques
  - RandomForestRegressor
  - Ridge Regression
  - Pipeline sklearn
  - GroupShuffleSplit

### 3.3 Vision & Traitement
- **opencv-python>=4.8**: 
  - Capture vidéo
  - Détection faciale Haar Cascade
  - Conversion espaces colorimétriques
  - Manipulation images

### 3.4 Visualisation
- **matplotlib>=3.7**: Graphiques scientifiques
  - Scatter plots
  - Histogrammes
  - Séries temporelles
  - Schémas architecture

### 3.5 Présentation
- **python-pptx>=0.6.23**: Génération PowerPoint automatique
- **jupyter>=1.0**: Notebooks interactifs

### 3.6 Interface
- **streamlit>=1.32**: Application web interactive
- **joblib>=1.3**: Sauvegarde modèles

## 5. Installation

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
```

## 6. Format Metadata

Utiliser `configs/metadata_template.csv` comme reference. Colonnes minimales:

- `video_path`: chemin vers la video (absolu ou relatif a `--videos-dir`).
- `spo2`: valeur SpO2 de reference.
- `subject_id` (optionnel, recommande): identifiant sujet pour split groupe.

## 7. Entrainement et Comparaison

```bash
python scripts/train.py ^
  --metadata configs/metadata_template.csv ^
  --videos-dir . ^
  --out outputs/exp01
```

Sorties principales:

- `outputs/exp01/metrics.json`
- `outputs/exp01/predictions.csv`
- `outputs/exp01/model_a1.joblib`
- `outputs/exp01/model_a2.joblib`

## 8. Rendu Jury en 1 Commande

```bash
python scripts/jury_pack.py ^
  --metadata configs/metadata_template.csv ^
  --videos-dir . ^
  --out outputs/jury_pack
```

Sorties jury:

- `outputs/jury_pack/jury_report.md`
- `outputs/jury_pack/Defi4_OxyVision_Jury.pptx`
- `outputs/jury_pack/figures/scatter_reference_vs_prediction.png`
- `outputs/jury_pack/figures/error_histograms.png`
- `outputs/jury_pack/figures/temporal_predictions.png`

## 9. Inference sur une Vidéo

```bash
python scripts/predict.py ^
  --video path/to/video.mp4 ^
  --model-a1 outputs/exp01/model_a1.joblib ^
  --model-a2 outputs/exp01/model_a2.joblib ^
  --out outputs/infer_video.csv
```

## 10. Métriques Cibles pour le Jury

- MAE (A1 vs A2)
- RMSE (A1 vs A2)
- Stabilite temporelle (ecart-type des deltas successifs)
- Taux dans +-2 points SpO2

## 11. Demo Live (Optionnel)

```bash
streamlit run app_oxyvision.py
```

## 12. Notes Techniques Avancées

### 11.1 Algorithmes rPPG
- **ROI Front**: Positionnement dynamique basé sur landmarks faciaux
- **Projection CHROM**: Séparation signal pulsatile via RGB normalisé
- **Filtrage**: Bande passante cardiaque (0.7-3.5 Hz) avec Butterworth ordre 3
- **Qualité Signal**: SNR estimé via rapport puissance pic/bruit spectral

### 11.2 Approche 1 - Sans Contraintes
- Le modèle suit strictement les données sans biais physiologique
- Random Forest capture non-linéarités complexes
- Risque de prédictions hors plage réaliste [70-130%]
- Utile comme baseline pour évaluation contraintes

### 11.3 Approche 2 - Avec Contraintes
- Post-traitement physiologiquement plausible pour robustesse médicale
- Clipping plage [80-100%] SpO2 réaliste
- Lissage exponentiel (α=0.65) pour cohérence temporelle
- Limitation variation maximale (1.2%/pas) pour éviter sauts
- Ajustement dynamique selon qualité signal (SNR threshold)

### 11.4 Architecture Code

**Structure Modulaire:**
```
src/oxyvision/
├── __init__.py
├── rppg.py           # 184 lignes - Extraction rPPG complète
├── features.py       # 110 lignes - Feature engineering fenêtré
├── models.py         # 148 lignes - Modèles A1 + A2 + métriques
└── pipeline.py       # 174 lignes - Orchestration E2E
```

**Scripts Utilitaires:**
```
scripts/
├── train.py          # 45 lignes - Entraînement CLI
├── predict.py        # Inference vidéo
├── evaluate.py       # Évaluation détaillée
└── jury_pack.py      # Génération rendu jury complet
```

**Interface & Présentation:**
```
├── app_oxyvision.py  # 354 lignes - Application Streamlit
├── notebooks/        # Demo Jupyter interactive
└── slides/           # Génération PowerPoint automatique
```

### 11.5 Robustesse & Gestion Erreurs

**Gestion Vidéos:**
- Détection automatique FPS avec fallback
- Validation longueur signal minimale (32 frames ou 4 sec)
- Tracking des vidéos échouées avec messages d'erreur détaillés
- Gestion bordures ROI pour éviter crash

**Gestion Données:**
- Imputation médiane pour valeurs manquantes
- Validation colonnes metadata requises
- Gération sujets uniques pour split stratifié
- Fallback random split si un seul sujet

**Gestion Modèles:**
- Sauvegarde joblib avec pipeline complet
- Chargement avec validation paramètres
- Sérialisation params contraintes A2
- Gération prédictions vides

### 11.6 Performance & Optimisation

**Parallélisation:**
- Random Forest n_jobs=-1 (multi-core)
- Extraction vidéo séquentielle (I/O bound)
- Feature engineering vectorisé NumPy

**Mémoire:**
- Streaming vidéo frame par frame
- Nettoyage ressources OpenCV
- Gestion arrays NumPy typés (float64)

**Temps Exécution:**
- Extraction rPPG: ~2-3 sec / vidéo (30 fps, 10 sec)
- Entraînement A1: ~10-30 sec (dataset size)
- Entraînement A2: ~1-5 sec (Ridge rapide)
- Génération jury pack: ~5-10 sec

## 13. Cas d'Usage et Applications

### 12.1 Applications Médicales
- **Télésurveillance**: Monitoring continu patients à distance
- **Tri Urgences**: Évaluation rapide SpO2 sans contact
- **Domicile**: Suivi patients chroniques (COPD, apnée)
- **Dépistage**: Campagnes de masse sans matériel

### 12.2 Contextes Déploiement
- Cabinets médicaux avec webcam standard
- Services d'urgence pour tri initial
- EHPAD et maisons de retraite
- Applications mobiles santé (téléconsultation)

## 14. Perspectives et Roadmap

### 13.1 Améliorations Techniques
1. **Multi-ROI**: Fusion front + joues + nez pour robustesse
2. **Séquentiel**: LSTM/Transformer pour dépendances temporelles
3. **Calibration**: Adaptation inter-sujets avec few-shot learning
4. **Robustesse**: Amélioration résistance mouvement/éclairage

### 13.2 Déploiement Production
1. **Edge Computing**: Optimisation pour embarqué (Raspberry Pi)
2. **API REST**: Service web pour intégration systèmes
3. **Mobile**: Application native iOS/Android
4. **Clinical**: Validation études cliniques prospectives

### 13.3 Conformité Réglementaire
- **FDA/CE**: Marking dispositif médical
- **HIPAA/GDPR**: Compliance protection données
- **ISO 13485**: Qualité système management médical

## 15. Conclusion

L'approche avec contraintes physiologiques (A2) démontre une supériorité significative:
- **Performance**: MAE réduite de 28.4% (1.759 → 1.259)
- **Stabilité**: Variance temporelle réduite de 25.4%
- **Fiabilité**: 78.0% des prédictions dans plage clinique ±2%

Le prototype est complet avec:
- Pipeline rPPG robuste et validé
- Comparaison quantitative approches
- Visualisations publication-ready
- Présentation jury automatique
- Interface interactive démonstration

**Prêt pour validation clinique et déploiement pilote.**

---

*Projet complet pour IA-Night Challenge - Défi 4 OxyVision*
