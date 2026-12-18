import json
import os
import time
from pathlib import Path
from typing import Callable, Optional

import keras
from keras import layers
import numpy as np
import tensorflow as tf


@keras.saving.register_keras_serializable(package="urbanflow")
class GraphConv(layers.Layer):
    """Convolution de graphe identique au notebook Colab (urbanflow>GraphConv)."""

    def __init__(self, units, adjacency, activation="relu", **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.adjacency_list = np.asarray(adjacency, dtype="float32").tolist()
        self.activation_name = activation
        self.activation = keras.activations.get(activation)

    def build(self, input_shape):
        self.adj = tf.constant(np.array(self.adjacency_list, dtype="float32"))
        self.w = self.add_weight(
            name="w",
            shape=(input_shape[-1], self.units),
            initializer="glorot_uniform",
        )
        self.b = self.add_weight(
            name="b",
            shape=(self.units,),
            initializer="zeros",
        )

    def call(self, x):  # x : (batch, L, N, F)
        agg = tf.einsum("nm,blmf->blnf", self.adj, x)
        return self.activation(tf.einsum("blnf,fu->blnu", agg, self.w) + self.b)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            units=self.units,
            adjacency=self.adjacency_list,
            activation=self.activation_name,
        )
        return cfg


def _make_infer_fn(model: keras.Model, seq_len: int, n_sensors: int) -> Callable[[tf.Tensor], tf.Tensor]:
    """Compile une fonction d'inférence dédiée à une fenêtre unitaire (1, L, N)."""

    @tf.function(
        input_signature=[tf.TensorSpec(shape=(1, seq_len, n_sensors), dtype=tf.float32)],
        reduce_retracing=True,
    )
    def infer(x: tf.Tensor) -> tf.Tensor:
        return model(x, training=False)

    return infer


class InputValidationError(ValueError):
    """Erreur de validation des dimensions ou du contenu de la requête."""


class ModelRegistry:
    """Charge une seule fois les modèles exportés, le scaler, l'adjacence et les métadonnées."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        default_dir = Path(__file__).resolve().parent.parent / "models"
        self.models_dir = Path(os.getenv("MODELS_DIR", str(default_dir))).resolve()
        self.meta: dict = {}
        self.mean: np.ndarray = np.array([], dtype="float32")
        self.std: np.ndarray = np.array([], dtype="float32")
        self.adj_raw: np.ndarray = np.array([], dtype="float32")
        self.adj_norm: np.ndarray = np.array([], dtype="float32")
        self.models: dict[str, keras.Model] = {}
        self.infer_fns: dict[str, Callable[[tf.Tensor], tf.Tensor]] = {}
        self.sensor_index_map: dict[int, int] = {}

    def load(self) -> None:
        meta_path = self.models_dir / "meta.json"
        scaler_path = self.models_dir / "scaler.npz"
        adj_raw_path = self.models_dir / "adjacency_raw.npy"
        adj_norm_path = self.models_dir / "adjacency_normalized.npy"

        for required in (meta_path, scaler_path, adj_raw_path, adj_norm_path):
            if not required.is_file():
                raise FileNotFoundError(f"Artefact manquant : {required}")

        with meta_path.open("r", encoding="utf-8") as f:
            self.meta = json.load(f)

        scaler = np.load(scaler_path)
        self.mean = np.asarray(scaler["mean"], dtype="float32")
        self.std = np.asarray(scaler["std"], dtype="float32")
        self.adj_raw = np.asarray(np.load(adj_raw_path), dtype="float32")
        self.adj_norm = np.asarray(np.load(adj_norm_path), dtype="float32")

        sensor_ids = [int(s) for s in self.meta["sensor_indices_pems228"]]
        self.sensor_index_map = {sid: idx for idx, sid in enumerate(sensor_ids)}
        n_sensors = len(sensor_ids)

        if self.mean.shape != (n_sensors,) or self.std.shape != (n_sensors,):
            raise ValueError(
                f"Forme du scaler invalide : mean={self.mean.shape}, std={self.std.shape}, attendu=({n_sensors},)"
            )
        if self.adj_raw.shape != (n_sensors, n_sensors) or self.adj_norm.shape != (n_sensors, n_sensors):
            raise ValueError(
                f"Forme d'adjacence invalide : raw={self.adj_raw.shape}, norm={self.adj_norm.shape}"
            )

        self.models.clear()
        self.infer_fns.clear()
        for name, filename in self.meta["models"].items():
            model_path = self.models_dir / filename
            if not model_path.is_file():
                raise FileNotFoundError(f"Modèle manquant pour '{name}' : {model_path}")
            model = keras.saving.load_model(model_path, compile=False)
            seq_len = int(self.meta["window_length"][name])

            infer_fn = _make_infer_fn(model, seq_len, n_sensors)
            # Warm-up au démarrage pour tracer le graphe avant la première requête HTTP.
            dummy = tf.zeros((1, seq_len, n_sensors), dtype=tf.float32)
            _ = infer_fn(dummy)

            self.models[name] = model
            self.infer_fns[name] = infer_fn

    @property
    def n_sensors(self) -> int:
        return len(self.meta["sensor_indices_pems228"])

    @property
    def horizon_steps(self) -> int:
        return int(self.meta["horizon_steps"])

    @property
    def step_minutes(self) -> int:
        return int(self.meta["step_minutes"])

    @property
    def horizons_minutes(self) -> list[int]:
        return [i * self.step_minutes for i in range(1, self.horizon_steps + 1)]

    def _validate_matrix(self, data: list[list[float]], expected_shape: tuple[int, int], field_name: str) -> np.ndarray:
        try:
            arr = np.asarray(data, dtype="float32")
        except (TypeError, ValueError) as exc:
            raise InputValidationError(
                f"Champ '{field_name}' invalide : matrice 2D de nombres attendue."
            ) from exc

        if arr.ndim != 2 or arr.shape != expected_shape:
            raise InputValidationError(
                f"Forme de '{field_name}' invalide : reçu {tuple(arr.shape)}, attendu {expected_shape}."
            )
        if not np.isfinite(arr).all():
            raise InputValidationError(f"Champ '{field_name}' contient des valeurs NaN ou infinies.")
        return arr

    def _check_adjacency(self, model_name: str, adjacency: Optional[list[list[float]]]) -> tuple[str, str]:
        status = "not_provided" if adjacency is None else self._match_adjacency_label(adjacency)
        used = "fixed_normalized_from_model" if model_name == "gcn_lstm" else "not_applicable"
        return status, used

    def _match_adjacency_label(self, adjacency: list[list[float]]) -> str:
        adj = self._validate_matrix(adjacency, (self.n_sensors, self.n_sensors), "adjacency")
        if np.allclose(adj, self.adj_norm, atol=1e-4):
            return "matched_normalized"
        if np.allclose(adj, self.adj_raw, atol=1e-4):
            return "matched_raw"
        raise InputValidationError(
            "La matrice d'adjacence fournie ne correspond pas au graphe fixe utilisé lors de "
            "l'entraînement (ni adjacency_normalized.npy, ni adjacency_raw.npy). "
            "Omettez 'adjacency' ou envoyez le graphe exporté par road-network-service."
        )

    def predict(
        self,
        model_name: str,
        window: list[list[float]],
        adjacency: Optional[list[list[float]]] = None,
        pems_sensor_id: Optional[int] = None,
    ) -> dict:
        if model_name not in self.infer_fns:
            raise InputValidationError(
                f"Modèle inconnu '{model_name}'. Disponibles : {sorted(self.infer_fns.keys())}."
            )

        seq_len = int(self.meta["window_length"][model_name])
        win = self._validate_matrix(window, (seq_len, self.n_sensors), "window")
        adj_status, adj_used = self._check_adjacency(model_name, adjacency)

        sensor_idx: Optional[int] = None
        if pems_sensor_id is not None:
            sensor_idx = self.sensor_index_map.get(int(pems_sensor_id))
            if sensor_idx is None:
                raise InputValidationError(
                    f"Capteur PeMSD7 inconnu : {pems_sensor_id}. "
                    "Consultez GET /metadata pour la liste sensor_indices_pems228."
                )

        t0 = time.perf_counter()
        x_norm = ((win - self.mean) / self.std).astype("float32")[np.newaxis, :, :]
        y_norm = self.infer_fns[model_name](tf.constant(x_norm)).numpy()[0]  # (H, N)
        y_pred = y_norm * self.std + self.mean
        latency_ms = (time.perf_counter() - t0) * 1000.0

        selected_sensor = None
        if sensor_idx is not None:
            selected_sensor = {
                "pems_sensor_id": int(pems_sensor_id),
                "index": sensor_idx,
                "values": [round(float(y_pred[h, sensor_idx]), 4) for h in range(self.horizon_steps)],
            }

        return {
            "model": model_name,
            "window_length": seq_len,
            "horizon_steps": self.horizon_steps,
            "step_minutes": self.step_minutes,
            "horizons_minutes": self.horizons_minutes,
            "n_sensors": self.n_sensors,
            "sensor_indices_pems228": [int(s) for s in self.meta["sensor_indices_pems228"]],
            "predictions": [[round(float(v), 4) for v in row] for row in y_pred],
            "selected_sensor": selected_sensor,
            "adjacency_status": adj_status,
            "adjacency_used": adj_used,
            "latency_ms": round(latency_ms, 3),
        }
