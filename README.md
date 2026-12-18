# UrbanFlow Smart (SAI-7) — Prévision à court terme de la vitesse du trafic par GCN-LSTM sur PeMSD7

> **Volet Deep Learning** du projet **UrbanFlow Smart (SAI-7)** — Projet JEE & Deep Learning (catalogue LACHGAR / OUDGHIRI).  
> **Auteurs :** Oussama Ech-Chourfi, Yasser Aboulkacem — EMSI Marrakech (Génie informatique et réseaux)  
> **Date :** Décembre 2026

![Python](https://img.shields.io/badge/Python-3.13.18-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.15.1-D00000?logo=keras&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20L4%20(23%20Go)-76B900?logo=nvidia&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-PeMSD7%20(50%20capteurs)-blue)

---

## Résumé

Ce dépôt regroupe l’expérimentation complète, les résultats bruts, le rapport scientifique, le support de présentation et les modèles exportés pour la prévision à court terme (**+5, +10 et +15 minutes**) de la vitesse du trafic routier sur **50 capteurs** du jeu de données réel **PeMSD7**.

Six approches sont comparées dans des **conditions expérimentales strictement contrôlées** (découpage chronologique sans fuite d’information, mêmes instants cibles pour toutes les longueurs de séquence, calibration **Optuna**, entraînement sur GPU **NVIDIA L4**, **3 graines aléatoires**) :

- **3 références (baselines)** : persistance, moyenne de fenêtre, régression Ridge ;
- **3 réseaux de neurones** : `LSTM` par capteur (4 451 paramètres), `GCN-LSTM` avec arêtes (99 843 paramètres) et `GCN-LSTM` sans arêtes (`Â = I`, ablation contrôlée à nombre de paramètres égal).

**Principaux enseignements :**
- Les réseaux battent la persistance de manière modeste mais constante (**MAE −3,5 %** et **RMSE −8,0 %** pour `GCN-LSTM` à `L = 48`, `R² = 0,941`).
- L’ablation contrôlée montre que **les arêtes du graphe réduisent la RMSE dans 12 comparaisons appariées sur 12** (gain de `0,035` à `0,070`), sans effet mesurable sur la MAE (`6/12`, écarts dans le bruit des graines).
- Allonger la fenêtre au-delà de `L = 12` à `24` (1 h à 2 h) apporte un gain très faible pour un coût mémoire/temps nettement plus élevé (**×2,7** de temps par époque et **×7,5** de VRAM pour le `GCN-LSTM` entre `L = 6` et `L = 48`).
- La régression **Ridge à `L = 6`** est très compétitive sur la RMSE (`3,225`, meilleure RMSE globale), mais se dégrade rapidement quand `L` augmente.

---

## Sommaire

1. [Questions de recherche](#questions-de-recherche)
2. [Contenu du dépôt](#contenu-du-dépôt)
3. [Données, graphe et protocole anti-fuite](#données-graphe-et-protocole-anti-fuite)
4. [Modèles comparés et ablation contrôlée](#modèles-comparés-et-ablation-contrôlée)
5. [Protocole expérimental et hyperparamètres](#protocole-expérimental-et-hyperparamètres)
6. [Résultats expérimentaux](#résultats-expérimentaux)
7. [Reproduire les expériences](#reproduire-les-expériences)
8. [Utiliser les modèles exportés](#utiliser-les-modèles-exportés)
9. [Intégration dans l’architecture UrbanFlow Smart](#intégration-dans-larchitecture-urbanflow-smart)
10. [Limites et travaux futurs](#limites-et-travaux-futurs)
11. [Références](#références)

---

## Questions de recherche

Première étape du module de prévision d’**UrbanFlow Smart**, cette étude répond à trois questions :

- **QR1 — Effet de l’architecture :** comment une référence simple, un réseau purement temporel (`LSTM`) et un réseau spatio-temporel sur graphe (`GCN-LSTM`) influencent-ils la précision à +5, +10 et +15 minutes ?
- **QR2 — Apport réel du graphe :** quelle part du gain provient des **arêtes** du graphe routier plutôt que de la capacité ou de la structure du réseau ?
- **QR3 — Compromis précision / coût :** quel équilibre observe-t-on entre précision, longueur de séquence d’entrée `L` et coût de calcul sur GPU, et quel modèle retenir pour le projet ?

---

## Contenu du dépôt

```text
.
├── README.md                                    # Documentation complète du dépôt
├── UrbanFlow_Smart_Colab_GPU executer.ipynb     # Notebook Colab exécuté (pipeline complet + sorties)
├── article_UrbanFlow.pdf                        # Article scientifique complet (8 pages, format IEEE)
├── UrbanFlow_Smart_Deep_Learning_theme.pptx     # Support de présentation (15 diapositives)
├── architicture.jpeg                            # Schéma d’architecture globale (Colab → Docker Compose)
└── urbanflow_smart/
    ├── best_params.json                         # Meilleurs hyperparamètres retenus par Optuna (L = 12)
    ├── export/                                  # Artefacts prêts pour le service ai-inference (FastAPI)
    │   ├── gcn_lstm_L48.keras                   # Modèle GCN-LSTM exporté (L = 48, graine 0, ~1,26 Mo)
    │   ├── lstm_L48.keras                       # Modèle LSTM exporté (L = 48, graine 0, ~92 Ko)
    │   ├── scaler.npz                           # Moyenne et écart-type par capteur (calculés sur le train)
    │   ├── adjacency_raw.npy                    # Matrice d’adjacence binaire brute (50 × 50)
    │   ├── adjacency_normalized.npy             # Matrice d’adjacence normalisée Â (50 × 50)
    │   └── meta.json                            # Métadonnées (modèles, L, horizon, indices capteurs, env.)
    └── runs/                                    # 48 fichiers JSON de résultats (historiques + métriques)
        ├── persistence_L{6,12,24,48}_s0.json
        ├── window_mean_L{6,12,24,48}_s0.json
        ├── ridge_L{6,12,24,48}_s0.json
        ├── lstm_L{6,12,24,48}_s{0,1,2}.json
        ├── gcn_lstm_noedges_L{6,12,24,48}_s{0,1,2}.json
        └── gcn_lstm_L{6,12,24,48}_s{0,1,2}.json
```

| Livrable | Rôle |
|---|---|
| [UrbanFlow_Smart_Colab_GPU executer.ipynb](./UrbanFlow_Smart_Colab_GPU%20executer.ipynb) | Notebook complet exécuté sur Google Colab (GPU NVIDIA L4) : téléchargement des données, graphe, Optuna, 36 entraînements neuronaux, baselines, figures et export. |
| [article_UrbanFlow.pdf](./article_UrbanFlow.pdf) | Rapport scientifique (8 pages) détaillant la méthodologie, l’ablation, les menaces à la validité et la bibliographie. |
| [UrbanFlow_Smart_Deep_Learning_theme.pptx](./UrbanFlow_Smart_Deep_Learning_theme.pptx) | Diaporama synthétique de soutenance (15 slides). |
| [architicture.jpeg](./architicture.jpeg) | Schéma d’architecture globale : pipeline d’entraînement Colab et déploiement Docker Compose. |
| [urbanflow_smart/best_params.json](./urbanflow_smart/best_params.json) | Hyperparamètres optimaux issus d’Optuna (`TUNE_SEQ_LEN = 12`). |
| [urbanflow_smart/export/meta.json](./urbanflow_smart/export/meta.json) | Contrat d’interface et métadonnées d’environnement pour l’inférence. |
| `urbanflow_smart/runs/*.json` | Traces individuelles des **48 exécutions** (12 baselines + 36 réseaux) incluant `val_mae`, `test_mae`, `test_rmse`, `test_r2`, `mae_per_sensor`, `mae_per_horizon`, `vram_mb`, `infer_ms_per_1000`, `history`. |

---

## Données, graphe et protocole anti-fuite

### Jeu de données PeMSD7
- **Source :** système PeMS (Caltrans), version préparée par Yu et al. (STGCN, IJCAI 2018), téléchargée automatiquement par le notebook depuis `VeritasYin/STGCN_IJCAI-18` (`PeMSD7_Full.zip` — non versionné dans ce dépôt).
- **Contenu brut :** vitesse moyenne de **228 capteurs** routiers (district 7, Californie) sur les jours ouvrés de **mai et juin 2012**, agrégée par pas de **5 minutes** (**12 672 pas de temps**), accompagnée de la matrice des distances routières `PeMSD7_W_228.csv`.
- **Remarque sur les unités :** le notebook et les diapositives affichent les vitesses en `km/h` par convention, tandis que l’article scientifique précise prudemment que PeMS publie habituellement les vitesses en **miles par heure (mph)** et les rapporte en unité brute du jeu de données `u` sans conversion.

### Sélection des capteurs et construction du graphe (statique, une seule fois)
- **Distances normalisées :** `d_ij = distance_ij / 10 000`.
- **Noyau gaussien seuillé** (pour `i ≠ j`) :

$$A_{ij} = \mathbb{1}\!\left[\exp\!\left(-\frac{d_{ij}^2}{\sigma^2}\right) \ge \varepsilon\right], \quad \sigma^2 = 0{,}1,\ \varepsilon = 0{,}5$$

- **Sélection déterministe de `N = 50` capteurs** : les 50 stations ayant le degré le plus élevé dans le graphe complet de 228 capteurs (tri stable par degré décroissant, indices exacts enregistrés dans `export/meta.json` sous `sensor_indices_pems228`).
- **Topologie retenue :** **50 nœuds**, **228 arêtes** non orientées, **degré moyen = 9,1**, **1 capteur isolé**.
- **Normalisation symétrique avec boucles propres** (Kipf & Welling) :

$$\hat{A} = D^{-1/2}(A + I)D^{-1/2}$$

### Découpage chronologique et règles anti-fuite
- **Tâche :** prédire les `H = 3` prochains pas (**+5, +10, +15 min**) à partir d’une fenêtre passée de `L` pas, avec `L ∈ {6, 12, 24, 48}` (**30 min à 4 h**).
- **Split chronologique strict (70 % / 15 % / 15 %)** sans mélange aléatoire : les cibles de chaque exemple restent intégralement dans leur partition.
- **Comparaison équitable entre longueurs `L` :** la partition d’entraînement démarre à `T_START = max(SEQ_LENS) = 48` ; toutes les longueurs `L` sont ainsi évaluées sur **exactement les mêmes instants cibles**.
- **Normalisation sans fuite :** moyenne et écart-type par capteur calculés **uniquement sur le jeu d’entraînement** (`z-score`).

| Partition | Pas de temps | Exemples (`H = 3`) | Moyenne ± écart-type (`u`)* | % de valeurs `< 40 u`* |
|---|---:|---:|---:|---:|
| Entraînement (70 %) | 8 870 | 8 820 | 59,3 ± 12,7 | 10,8 % |
| Validation (15 %) | 1 901 | 1 899 | 58,3 ± 13,3 | 12,4 % |
| Test (15 %) | 1 901 | 1 899 | 58,1 ± 13,4 | 13,0 % |

*\*Statistiques issues du Tableau II de [article_UrbanFlow.pdf](./article_UrbanFlow.pdf).*

---

## Modèles comparés et ablation contrôlée

### 1. Références déterministes (sans deep learning)
- **Persistance :** répète la dernière vitesse observée `x_{t−1}` sur les 3 horizons.
- **Moyenne de fenêtre :** répète la moyenne des `L` derniers pas sur les 3 horizons.
- **Ridge :** régression linéaire régularisée sur la fenêtre aplatie (`L × 50` entrées → `3 × 50` sorties), avec `α ∈ {1, 10, 100, 1000}` sélectionné sur la MAE de validation.

### 2. Réseaux de neurones (poids partagés entre capteurs)
- **`LSTM` (référence temporelle) :** lit indépendamment la série de chaque capteur via `TimeDistributed(LSTM(32))` → `Dropout(0,0)` → `Dense(3)` (**4 451 paramètres**). Aucune information spatiale.
- **`GCN-LSTM` (architecture principale) :** applique à chaque pas de temps `τ` une couche personnalisée `GraphConv(64)` suivie d’une **connexion résiduelle par concaténation** avec le signal brut du capteur (pour éviter la dilution du signal propre lors du lissage), puis un `TimeDistributed(LSTM(128))` → `Dropout(0,2)` → `Dense(3)` (**99 843 paramètres**) :

$$Z^{(\tau)} = \mathrm{ReLU}\!\left(\hat{A} X^{(\tau)} W + b\right), \quad X^{(\tau)} \in \mathbb{R}^{N \times 1},\ W \in \mathbb{R}^{1 \times 64}$$

- **`GCN-LSTM sans arêtes` (ablation contrôlée) :** architecture et hyperparamètres strictement identiques au `GCN-LSTM`, mais avec **`Â = I`** (**99 843 paramètres**).

```mermaid
flowchart LR
    X["Entrée X (B, L, 50)"] --> R["Reshape (B, L, 50, 1)"]
    R --> G["GraphConv (Â, 64 unités, ReLU)"]
    R --> C["Concatenate (connexion résiduelle)"]
    G --> C
    C --> P["Permute (B, 50, L, 65)"]
    P --> L["TimeDistributed LSTM (128 unités)"]
    L --> D["Dropout (0,2)"]
    D --> O["Dense (3 horizons) + Permute"]
    O --> Y["Sortie Ŷ (B, 3, 50)"]
```

Cette conception permet de séparer :
- **`LSTM` → `GCN-LSTM sans arêtes` :** effet de la capacité et de la structure (`4 451` vs `99 843` paramètres) ;
- **`GCN-LSTM sans arêtes` → `GCN-LSTM` :** effet **pur des arêtes du graphe**, à nombre de paramètres strictement égal.

---

## Protocole expérimental et hyperparamètres

| Paramètre | Valeur |
|---|---|
| Environnement matériel | Google Colab — **NVIDIA L4 (23 034 MiB)** |
| Environnement logiciel | TensorFlow `2.21.0` · Keras `3.15.1` · Python `3.13.18` |
| Optimiseur / perte | `Adam` / `MSE` (sur données normalisées) |
| Planification du taux d’apprentissage | `ReduceLROnPlateau` (`factor = 0,5`, `patience = 4`, `min_lr = 1e-5`) |
| Budget d’entraînement | `60` époques max · `EarlyStopping` sur `val_loss` (`patience = 8`, `restore_best_weights = True`) |
| Calibration | **Optuna (TPE)**, `15` essais / modèle, `25` époques max, à `L = 12`, objectif = `val_mae` |
| Répétitions | **3 graines** (`0, 1, 2`) → moyenne ± écart-type (36 entraînements neuronaux) |
| Sélection du meilleur `L` | Sur la **validation** (`val_mae`), jamais sur le test |
| Métriques d’évaluation | Dé-normalisées (`u`) sur tout le jeu de test : `MAE`, `RMSE`, `R²`, par horizon et par capteur |

### Hyperparamètres retenus (`urbanflow_smart/best_params.json`)

| Modèle | `units` (LSTM) | `gcn_units` | `dropout` | `lr` | `batch_size` | Paramètres |
|---|---:|---:|---:|---:|---:|---:|
| `lstm` | 32 | — | 0,0 | `2,78e-3` | 128 | 4 451 |
| `gcn_lstm` / `gcn_lstm_noedges` | 128 | 64 | 0,2 | `2,61e-3` | 128 | 99 843 |

*Note de transparence : dans la cellule 16 du notebook exécuté, le `lstm` avait été calibré lors d’un passage antérieur (`batch_size ∈ {64, 128, 256}`, mis en cache dans `best_params.json`), tandis que la version active exécutée pour `gcn_lstm` explorait `batch_size ∈ {128, 256, 512}` (durée Optuna : 1 849 s pour `gcn_lstm`, et 2 172 s pour `lstm` selon l’article). Les deux modèles ont finalement retenu `batch_size = 128`.*

---

## Résultats expérimentaux

> Toutes les métriques ci-dessous sont vérifiées directement à partir des 48 fichiers JSON dans `urbanflow_smart/runs/` (exprimées en unité brute `u` après dé-normalisation ; **plus bas = meilleur**, sauf `R²`).

### 1. Comparaison globale sur le jeu de test (moyenne ± écart-type sur 3 graines)

| Modèle | MAE `L=6` | MAE `L=12` | MAE `L=24` | MAE `L=48` | RMSE `L=6` | RMSE `L=12` | RMSE `L=24` | RMSE `L=48` |
|---|---|---|---|---|---|---|---|---|
| Persistance | 1,919 | 1,919 | 1,919 | 1,919 | 3,533 | 3,533 | 3,533 | 3,533 |
| Moyenne de fenêtre | 2,652 | 3,388 | 4,634 | 6,567 | 5,109 | 6,435 | 8,294 | 10,642 |
| Ridge | 1,968 | 2,039 | 2,162 | 2,407 | **3,225** | 3,328 | 3,459 | 3,720 |
| `lstm` | 1,887 ± 0,012 | 1,876 ± 0,020 | 1,874 ± 0,010 | 1,867 ± 0,010 | 3,388 ± 0,008 | 3,371 ± 0,025 | 3,351 ± 0,005 | 3,329 ± 0,013 |
| `gcn_lstm_noedges` | 1,898 ± 0,002 | **1,849 ± 0,010** | 1,863 ± 0,017 | 1,857 ± 0,010 | 3,392 ± 0,005 | 3,332 ± 0,010 | 3,335 ± 0,011 | 3,305 ± 0,006 |
| `gcn_lstm` | 1,887 ± 0,006 | 1,867 ± 0,010 | 1,863 ± 0,008 | 1,853 ± 0,019 | 3,323 ± 0,010 | 3,297 ± 0,003 | 3,283 ± 0,011 | **3,251 ± 0,018** |

Repères `R²` sur le test : Persistance = `0,931` · Ridge (`L=6`) = `0,942` · `lstm` (`L=48`) = `0,938` · `gcn_lstm_noedges` (`L=48`) = `0,939` · `gcn_lstm` (`L=48`) = `0,941`.  
Par rapport à la persistance, `gcn_lstm` (`L=48`) réduit la MAE de **−3,46 %** et la RMSE de **−7,98 %**.

### 2. Ablation contrôlée : capacité vs arêtes du graphe

Écart moyen sur les 3 graines appariées (**positif = amélioration** ; entre parenthèses : nombre de graines favorables sur 3) :

| Effet mesuré | Métrique | `L=6` | `L=12` | `L=24` | `L=48` |
|---|---|---:|---:|---:|---:|
| Capacité (`lstm` → `noedges`) | ΔMAE | −0,010 (1/3) | +0,027 (3/3) | +0,011 (2/3) | +0,010 (3/3) |
| Capacité (`lstm` → `noedges`) | ΔRMSE | −0,004 (1/3) | +0,039 (3/3) | +0,016 (3/3) | +0,024 (3/3) |
| **Arêtes** (`noedges` → `gcn_lstm`) | ΔMAE | +0,010 (3/3) | −0,018 (0/3) | −0,001 (1/3) | +0,004 (2/3) |
| **Arêtes** (`noedges` → `gcn_lstm`) | **ΔRMSE** | **+0,070 (3/3)** | **+0,035 (3/3)** | **+0,052 (3/3)** | **+0,054 (3/3)** |
| Total (`lstm` → `gcn_lstm`) | ΔMAE | +0,000 (2/3) | +0,009 (1/3) | +0,010 (2/3) | +0,014 (2/3) |
| Total (`lstm` → `gcn_lstm`) | ΔRMSE | +0,065 (3/3) | +0,074 (3/3) | +0,069 (3/3) | +0,078 (3/3) |

- Sur la **RMSE**, l’ajout des arêtes est bénéfique dans **12/12 comparaisons appariées** et explique ~**69 %** du gain total à `L = 48` (`0,054 / 0,078`).
- Sur la **MAE**, l’effet des arêtes reste dans le bruit (`6/12` comparaisons favorables). Les résultats sont qualifiés d’*indicatifs* (avec 3 graines, le plus petit *p* exact bilatéral d’un test de Wilcoxon vaut `0,25`).

### 3. Erreur MAE par horizon et bilan par capteur (`L = 48`, sauf Ridge à `L = 6`)

| Modèle | +5 min | +10 min | +15 min |
|---|---:|---:|---:|
| Persistance | 1,349 | 1,968 | 2,441 |
| Ridge (`L=6`) | 1,364 | 2,020 | 2,521 |
| `lstm` | 1,308 | 1,906 | 2,385 |
| `gcn_lstm_noedges` | **1,296** | **1,897** | 2,377 |
| `gcn_lstm` | 1,310 | **1,897** | **2,352** |

Par capteur à `L = 48`, `gcn_lstm` bat :
- `lstm` sur **33 / 50** capteurs ;
- `gcn_lstm_noedges` sur **28 / 50** capteurs ;
- la persistance sur **42 / 50** capteurs (`lstm` : **47 / 50** ; `gcn_lstm_noedges` : **44 / 50**).

### 4. Coût de calcul sur GPU NVIDIA L4 (moyenne sur 3 graines)

| Modèle | `L` | Paramètres | Époques moy. | s / époque | Temps train (s) | VRAM max (Mo) | Inférence (ms / 1 000 fen.)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lstm` | 6 | 4 451 | 56,3 | 3,72 | 209,5 | 86 | 87,6 |
| `lstm` | 12 | 4 451 | 52,0 | 4,46 | 230,0 | 146 | 95,2 |
| `lstm` | 24 | 4 451 | 51,0 | 5,88 | 299,7 | 270 | 118,5 |
| `lstm` | 48 | 4 451 | 54,3 | 8,69 | 472,3 | 539 | 163,7 |
| `gcn_lstm_noedges` | 6 | 99 843 | 26,7 | 4,36 | 115,5 | 625 | 87,9 |
| `gcn_lstm_noedges` | 12 | 99 843 | 47,3 | 4,82 | 228,1 | 1 207 | 96,1 |
| `gcn_lstm_noedges` | 24 | 99 843 | 31,7 | 7,00 | 221,6 | 2 346 | 137,2 |
| `gcn_lstm_noedges` | 48 | 99 843 | 32,7 | 11,01 | 359,6 | 4 780 | 235,5 |
| `gcn_lstm` | 6 | 99 843 | 47,0 | 4,08 | 190,7 | 631 | 91,3 |
| `gcn_lstm` | 12 | 99 843 | 36,7 | 4,90 | 179,4 | 1 208 | 93,2 |
| `gcn_lstm` | 24 | 99 843 | 31,0 | 7,04 | 217,6 | 2 343 | 138,8 |
| `gcn_lstm` | 48 | 99 843 | 32,7 | 11,01 | 359,6 | 4 739 | 233,8 |

*\*Par lot (`batch_size = 512`). La latence unitaire (~337–365 ms) enregistrée dans les JSON est dominée par le surcoût d’appel du framework TensorFlow en exécution eager et n’est donc pas représentative d’une latence de production.*  
Durée totale des 36 entraînements neuronaux : **154,2 min** de calcul pur (`167,2 min` temps mur dans le notebook Colab).

### 5. Convergence, sélection sur validation et modèle exporté
- **Plafond de 60 époques :** **6 entraînements** sur 36 ont atteint la limite de 60 époques — **5 runs `lstm`** (`L=6 s0`, `L=6 s2`, `L=12 s1`, `L=12 s2`, `L=48 s2`) et **1 run `gcn_lstm`** (`L=6 s2`, meilleur epoch 54).
- **Classement sur `val_mae` (moyenne 3 graines) :**
  1. `gcn_lstm_noedges`, `L = 12` → `val_mae = 1,923` (`test_mae = 1,849`, `test_rmse = 3,332`) — *gagnant enregistré dans `meta.json` sous `winner_validation`*
  2. `gcn_lstm_noedges`, `L = 48` → `val_mae = 1,930`
  3. `gcn_lstm`, `L = 48` → `val_mae = 1,931` (`test_mae = 1,853`, `test_rmse = 3,251`)
  4. `gcn_lstm_noedges`, `L = 24` → `val_mae = 1,936`
  5. `lstm`, `L = 48` → `val_mae = 1,941`
- **Modèles exportés :** `gcn_lstm_L48.keras` (graine 0, `test_mae = 1,841`, `test_rmse = 3,240`) est retenu car c’est l’architecture imposée par le sujet et elle obtient la meilleure RMSE parmi les réseaux à toutes les longueurs ; `lstm_L48.keras` (graine 0, `test_mae = 1,864`, `test_rmse = 3,334`) est exporté comme modèle de comparaison.

### Réponses synthétiques aux questions de recherche
- **QR1 :** gains modestes mais constants face à la persistance (MAE −3,5 %, RMSE −8,0 %) ; `Ridge (L=6)` reste surprenamment compétitif en RMSE (`3,225`) mais diverge avec `L`.
- **QR2 :** les arêtes réduisent systématiquement les **grosses erreurs** (RMSE améliorée **12/12**) mais pas la MAE moyenne.
- **QR3 :** `L = 12` à `24` offre le meilleur compromis précision / coût ; `L = 48` est exporté pour maximiser la RMSE sur le GPU L4 malgré une empreinte VRAM élevée (~4,7 Go).

---

## Reproduire les expériences

### Option A — Google Colab GPU (recommandé)
1. Ouvrir [UrbanFlow_Smart_Colab_GPU executer.ipynb](./UrbanFlow_Smart_Colab_GPU%20executer.ipynb) dans Google Colab.
2. Activer le GPU : `Exécution > Modifier le type d’exécution > GPU` (T4 ou L4).
3. Vérifier l’exécution en mode rapide avec `QUICK_TEST = True` (étape 2 : 20 capteurs, `L ∈ {6, 12}`, 1 graine, 2 époques).
4. Passer `QUICK_TEST = False` (et `SAVE_TO_DRIVE = True` pour reprendre après déconnexion), puis exécuter toutes les cellules.
5. Les données `PeMSD7_Full.zip` sont téléchargées automatiquement à l’étape 3. Grâce au cache JSON dans `urbanflow_smart/runs/`, les entraînements déjà réalisés ne sont pas recalculés.

### Option B — Exécution locale (Python 3.10–3.13 + GPU CUDA recommandé)
```bash
pip install numpy pandas matplotlib scikit-learn optuna "tensorflow>=2.20" "keras>=3.10" jupyter
jupyter notebook "UrbanFlow_Smart_Colab_GPU executer.ipynb"
```
*Penser à mettre `SAVE_TO_DRIVE = False` en local (déjà géré automatiquement hors Colab) et à compter ~2 h 45 sur un GPU L4 pour relancer intégralement les 36 entraînements sans cache.*

---

## Utiliser les modèles exportés

Les artefacts dans `urbanflow_smart/export/` sont autonomes. Comme `gcn_lstm_L48.keras` utilise la couche personnalisée `GraphConv` (enregistrée sous `package="urbanflow"`), celle-ci doit être **définie et enregistrée avant `keras.saving.load_model()`** :

```python
import json
import numpy as np
import tensorflow as tf
import keras
from keras import layers

@keras.saving.register_keras_serializable(package="urbanflow")
class GraphConv(layers.Layer):
    def __init__(self, units, adjacency, activation="relu", **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.adjacency_list = np.asarray(adjacency, dtype="float32").tolist()
        self.activation_name = activation
        self.activation = keras.activations.get(activation)

    def build(self, input_shape):
        self.adj = tf.constant(np.array(self.adjacency_list, dtype="float32"))
        self.w = self.add_weight(name="w", shape=(input_shape[-1], self.units), initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(self.units,), initializer="zeros")

    def call(self, x):  # x : (batch, L, N, F)
        agg = tf.einsum("nm,blmf->blnf", self.adj, x)
        return self.activation(tf.einsum("blnf,fu->blnu", agg, self.w) + self.b)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(units=self.units, adjacency=self.adjacency_list, activation=self.activation_name)
        return cfg

meta = json.load(open("urbanflow_smart/export/meta.json"))
scaler = np.load("urbanflow_smart/export/scaler.npz")
mean, std = scaler["mean"], scaler["std"]  # shape: (50,)

model = keras.saving.load_model("urbanflow_smart/export/gcn_lstm_L48.keras")

# Exemple : fenêtre brute X_raw de forme (batch, 48, 50) dans l'ordre meta["sensor_indices_pems228"]
X_norm = ((X_raw - mean) / std).astype("float32")
Y_norm = model.predict(X_norm, verbose=0)  # shape: (batch, 3, 50) -> +5, +10, +15 min
Y_pred = Y_norm * std + mean               # dé-normalisation dans l'unité d'origine
```

---

## Intégration dans l’architecture UrbanFlow Smart

Ce dépôt couvre **uniquement le volet Deep Learning** (pipeline hors production sur Google Colab : expérimentation, analyse scientifique et export des modèles `.keras`, `.npz`, `.npy`). Dans la plateforme cible **UrbanFlow Smart (JEE & DL)** déployée avec **Docker Compose**, ces artefacts sont consommés par le microservice **`ai-inference` (Python / FastAPI)** :

![Architecture globale d’UrbanFlow Smart](./architicture.jpeg)

*Figure — Architecture globale d’UrbanFlow Smart : pipeline d’entraînement hors production (Google Colab) et déploiement en production (Docker Compose) reliant l’interface web, les services métier Spring Boot (`road-network-service`, `traffic-data-service`, `traffic-forecast-service`), le service d’inférence IA (`ai-inference` / FastAPI) et la base PostgreSQL.*

---

## Limites et travaux futurs

### Limites principales (voir Section VI de l’article)
- **Sous-ensemble réduit et biais de sélection :** `50` capteurs sur `228`, choisis parmi les plus connectés (ce qui peut favoriser les modèles à graphe) ; un seul jeu de données (PeMSD7, deux mois de 2012).
- **Graphe statique et absence de variables exogènes :** arêtes fondées uniquement sur la distance routière (pas d’heure, jour de semaine, météo ni incidents).
- **Dérive temporelle train → test :** vitesse moyenne légèrement plus faible en test (`58,1` vs `59,3 u`) et plus de congestion (`13,0 %` vs `10,8 %` sous `40 u`).
- **Incertitude statistique et convergence :** seulement 3 graines (pas de test formel concluant), écarts de MAE `< 0,02` non interprétables ; 6 entraînements ont atteint 60 époques (5 `lstm` et 1 `gcn_lstm`).
- **Égalité de capacité non garantie entre `lstm` et `gcn_lstm` :** `4 451` vs `99 843` paramètres (compensée par la variante `gcn_lstm_noedges` pour isoler l’effet des arêtes).
- **Unité brute et reproductibilité GPU :** pas de conversion d’unité `u` (`mph` probable PeMS vs libellé `km/h` du notebook/diaporama) ; le calcul GPU peut présenter un léger non-déterminisme malgré des graines fixes.

### Pistes de travail futur
1. Étendre l’évaluation à l’ensemble des **228 capteurs**, à davantage de graines et à d’autres jeux de données (ex. METR-LA, PEMS-BAY).
2. Enrichir l’entrée avec des **variables temporelles** (encodage cyclique de l’heure et du jour de la semaine).
3. Tester des **horizons plus longs** (+30, +45, +60 min) et des **graphes adaptatifs**.
4. Comparer avec un **STGCN complet** et des architectures récentes (Graph WaveNet, DCRNN).
5. Déployer les modèles exportés dans `ai-inference` (FastAPI) avec suivi continu de l’erreur en production.

---

## Références

1. B. Yu, H. Yin, Z. Zhu, *"Spatio-temporal graph convolutional networks: a deep learning framework for traffic forecasting,"* Proc. IJCAI, 2018.
2. Y. Li, R. Yu, C. Shahabi, Y. Liu, *"Diffusion convolutional recurrent neural network: data-driven traffic forecasting,"* Proc. ICLR, 2018.
3. Z. Wu, S. Pan, G. Long, J. Jiang, C. Zhang, *"Graph WaveNet for deep spatial-temporal graph modeling,"* Proc. IJCAI, 2019.
4. L. Zhao et al., *"T-GCN: a temporal graph convolutional network for traffic prediction,"* IEEE Trans. Intell. Transp. Syst., 21(9), pp. 3848–3858, 2020.
5. T. N. Kipf, M. Welling, *"Semi-supervised classification with graph convolutional networks,"* Proc. ICLR, 2017.
6. S. Hochreiter, J. Schmidhuber, *"Long short-term memory,"* Neural Computation, 9(8), pp. 1735–1780, 1997.
7. A. E. Hoerl, R. W. Kennard, *"Ridge regression: biased estimation for nonorthogonal problems,"* Technometrics, 12(1), pp. 55–67, 1970.
8. D. P. Kingma, J. Ba, *"Adam: a method for stochastic optimization,"* Proc. ICLR, 2015.
9. T. Akiba et al., *"Optuna: a next-generation hyperparameter optimization framework,"* Proc. KDD, 2019.
10. D. R. Roberts et al., *"Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure,"* Ecography, 40(8), pp. 913–929, 2017.
11. C. Chen et al., *"Freeway performance measurement system: mining loop detector data,"* Transportation Research Record, no. 1748, 2001.
12. Documentation Keras, *"Traffic forecasting using graph neural networks and LSTM,"* https://keras.io/examples/timeseries/timeseries_traffic_forecasting/.
