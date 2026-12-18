from typing import Literal, Optional

from pydantic import BaseModel, Field


ModelName = Literal["gcn_lstm", "lstm"]


class PredictRequest(BaseModel):
    model: ModelName = Field(
        default="gcn_lstm",
        description="Modèle à utiliser pour la prévision : 'gcn_lstm' ou 'lstm'.",
    )
    window: list[list[float]] = Field(
        ...,
        description=(
            "Fenêtre temporelle des vitesses brutes de forme (L, N) = (48, 50), "
            "avec les capteurs dans l'ordre exact de meta.json['sensor_indices_pems228']."
        ),
    )
    adjacency: Optional[list[list[float]]] = Field(
        default=None,
        description=(
            "Matrice d'adjacence optionnelle (50, 50), brute ou normalisée. "
            "Le modèle gcn_lstm_L48.keras embarque le graphe fixe normalisé utilisé à l'entraînement ; "
            "si ce champ est fourni, la compatibilité est vérifiée."
        ),
    )
    pems_sensor_id: Optional[int] = Field(
        default=None,
        description=(
            "Optionnel : identifiant PeMSD7 (parmi sensor_indices_pems228) pour extraire "
            "les prévisions dédiées à ce capteur dans selected_sensor."
        ),
    )


class SelectedSensorPrediction(BaseModel):
    pems_sensor_id: int
    index: int
    values: list[float]


class PredictResponse(BaseModel):
    model: ModelName
    window_length: int
    horizon_steps: int
    step_minutes: int
    horizons_minutes: list[int]
    n_sensors: int
    sensor_indices_pems228: list[int]
    predictions: list[list[float]]
    selected_sensor: Optional[SelectedSensorPrediction] = None
    adjacency_status: Literal["not_provided", "matched_normalized", "matched_raw"]
    adjacency_used: Literal["fixed_normalized_from_model", "not_applicable"]
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok"]
    models_loaded: list[str]
    models_dir: str
    environment: dict


class MetadataResponse(BaseModel):
    available_models: list[str]
    window_length: dict[str, int]
    horizon_steps: int
    step_minutes: int
    horizons_minutes: list[int]
    n_sensors: int
    sensor_indices_pems228: list[int]
    winner_validation: dict
    training_environment: dict
    adjacency_note: str
