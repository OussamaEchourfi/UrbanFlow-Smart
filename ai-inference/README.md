# UrbanFlow Smart — `ai-inference` (FastAPI)

Microservice d'inférence IA chargé de servir les modèles exportés **LSTM** (`lstm_L48.keras`) et **GCN-LSTM** (`gcn_lstm_L48.keras`) pour prédire les vitesses de trafic à **+5, +10 et +15 minutes** sur les **50 capteurs PeMSD7**.

## Structure

```text
ai-inference/
├── app/
│   ├── __init__.py
│   ├── main.py           # Endpoints REST (/health, /metadata, /predict) + warm-up
│   ├── model_loader.py   # Couche custom GraphConv, chargement, normalisation, latence
│   └── schemas.py        # Schémas Pydantic v2 (validation stricte des formes)
├── models/               # Copie autonome de ../urbanflow_smart/export/
│   ├── gcn_lstm_L48.keras
│   ├── lstm_L48.keras
│   ├── scaler.npz
│   ├── adjacency_raw.npy
│   ├── adjacency_normalized.npy
│   └── meta.json
├── requirements.txt
├── Dockerfile
└── .dockerignore
```

## Lancer en local

```bash
cd ai-inference
python -m venv .venv
# Windows PowerShell : .venv\Scripts\Activate.ps1
# Linux / macOS      : source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Documentation interactive Swagger UI : `http://localhost:8000/docs`

## Lancer avec Docker

```bash
cd ai-inference
docker build -t urbanflow-ai-inference .
docker run --rm -p 8000:8000 urbanflow-ai-inference
```

Variable d'environnement optionnelle : `MODELS_DIR` (défaut : `/app/models` en Docker, `./models` en local).

## Endpoints REST

| Méthode | Chemin | Description |
|---|---|---|
| `GET` | `/health` | Vérifie que les modèles sont chargés et renvoie l'environnement. |
| `GET` | `/metadata` | Expose `sensor_indices_pems228`, `window_length`, `horizons_minutes`, etc. |
| `POST` | `/predict` | Prédit les 3 prochains pas de temps (`+5, +10, +15 min`) et renvoie `latency_ms`. |

### Contrat `POST /predict`

**Requête JSON :**
```json
{
  "model": "gcn_lstm",
  "window": [[60.1, 58.4, "... (50 valeurs)"], "... (48 pas de temps)"],
  "adjacency": null,
  "pems_sensor_id": 9
}
```

- `model` : `"gcn_lstm"` (défaut) ou `"lstm"`.
- `window` : matrice `(48, 50)` de vitesses brutes (non normalisées), dans l'ordre exact de `GET /metadata -> sensor_indices_pems228`.
- `adjacency` *(optionnel)* : matrice `(50, 50)` brute ou normalisée. `gcn_lstm_L48.keras` embarque déjà le graphe fixe normalisé de l'entraînement ; si une matrice différente est envoyée, l'API renvoie une erreur `422`.
- `pems_sensor_id` *(optionnel)* : ID PeMSD7 (ex. `9`) pour obtenir directement le bloc `selected_sensor`.

**Réponse JSON (exemple illustratif) :**
```json
{
  "model": "gcn_lstm",
  "window_length": 48,
  "horizon_steps": 3,
  "step_minutes": 5,
  "horizons_minutes": [5, 10, 15],
  "n_sensors": 50,
  "sensor_indices_pems228": [9, 18, "..."],
  "predictions": [["... (50)"], ["... (50)"], ["... (50)"]],
  "selected_sensor": {
    "pems_sensor_id": 9,
    "index": 0,
    "values": [59.82, 59.41, 59.05]
  },
  "adjacency_status": "not_provided",
  "adjacency_used": "fixed_normalized_from_model",
  "latency_ms": 0.0
}
```
*(Les valeurs numériques ci-dessus sont purement illustratives.)*

## Test rapide en Python

```python
import urllib.request, json

payload = {
    "model": "gcn_lstm",
    "window": [[60.0] * 50 for _ in range(48)],
    "pems_sensor_id": 9,
}
req = urllib.request.Request(
    "http://localhost:8000/predict",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    data = json.loads(resp.read().decode("utf-8"))
print("Modèle :", data["model"], "| Latence (ms) :", data["latency_ms"])
print("Capteur 9 (+5, +10, +15 min) :", data["selected_sensor"])
```
