import os
from contextlib import asynccontextmanager

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from fastapi import FastAPI, HTTPException

from .model_loader import InputValidationError, ModelRegistry
from .schemas import HealthResponse, MetadataResponse, PredictRequest, PredictResponse

registry = ModelRegistry()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registry.load()
    yield


app = FastAPI(
    title="UrbanFlow Smart — ai-inference",
    description=(
        "Microservice d'inférence FastAPI pour la prévision à court terme (+5, +10, +15 min) "
        "de la vitesse du trafic sur PeMSD7 (50 capteurs) avec LSTM et GCN-LSTM."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _ensure_loaded() -> None:
    if not registry.infer_fns:
        raise HTTPException(status_code=503, detail="Modèles non chargés.")


@app.get("/health", response_model=HealthResponse, tags=["Système"])
def health():
    _ensure_loaded()
    return HealthResponse(
        status="ok",
        models_loaded=sorted(registry.infer_fns.keys()),
        models_dir=str(registry.models_dir),
        environment=registry.meta.get("environment", {}),
    )


@app.get("/metadata", response_model=MetadataResponse, tags=["Modèles"])
def metadata():
    _ensure_loaded()
    return MetadataResponse(
        available_models=sorted(registry.infer_fns.keys()),
        window_length=registry.meta["window_length"],
        horizon_steps=registry.horizon_steps,
        step_minutes=registry.step_minutes,
        horizons_minutes=registry.horizons_minutes,
        n_sensors=registry.n_sensors,
        sensor_indices_pems228=[int(s) for s in registry.meta["sensor_indices_pems228"]],
        winner_validation=registry.meta.get("winner_validation", {}),
        training_environment=registry.meta.get("environment", {}),
        adjacency_note=(
            "gcn_lstm_L48.keras embarque la matrice d'adjacence normalisée fixe (50x50). "
            "Le champ 'adjacency' dans POST /predict est optionnel : s'il est fourni, sa "
            "conformité avec adjacency_normalized.npy ou adjacency_raw.npy est vérifiée."
        ),
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inférence"])
def predict(request: PredictRequest):
    _ensure_loaded()
    try:
        result = registry.predict(
            model_name=request.model,
            window=request.window,
            adjacency=request.adjacency,
            pems_sensor_id=request.pems_sensor_id,
        )
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictResponse(**result)
