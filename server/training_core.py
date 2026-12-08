"""Model training layer of the Likelihood catalogue server.

Training reuses the existing sandbox of :mod:`server_core` (``run_invoke``) instead of
spawning its own child interpreter: a job is a persisted record that, when started,
builds the constructor of a catalog model, calls a fitting method inside the sandbox
and asks the child to pickle the live instance into an artifact file
(``run_invoke(..., save_path=...)``).  A second kind, ``evaluate``, loads that
artifact back through the model's own ``load``/``load_model`` loader and runs a
scoring method on it.

Design notes
------------
* A training job is stateless at the process level: it runs in a background
  worker of a ``ThreadPoolExecutor`` that calls ``core.run_invoke`` in a fresh
  child interpreter.  If the server restarts, running jobs are marked ``failed``
  (a worker that dies with the process cannot resume a fitting loop).
* Artifacts live under ``STORE_DIR/artifacts/<artifact_id>/``; the child writes
  the model using its native saver when available (or a Keras/pickle fallback)
  and this module adds ``artifact.json`` and the serving ``load_path``.  Deleting
  a fit job deletes its folder; an evaluate job keeps the artifact reference of
  the fit job that owns it.
* Nothing here duplicates model loading: artifacts are only *paths* that a later
  deployment (``serving_core``) or an evaluation job resolves through the
  catalog model's declared loaders.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cross_validation
import server_core as core
import training_datasets
from serving_core import iso

LOGGER = logging.getLogger("likelihood.training")

#: Maximum number of series-analysis results / forecasts kept in memory.
MAX_SERIES_CACHE = max(4, int(os.environ.get("LM_TRAINING_SERIES_CACHE") or 24))
#: Directory that keeps ``jobs.json`` and the ``artifacts/`` folder.  Tests inject a
#: temporary directory; production can point ``LM_TRAINING_STORE`` to a volume.
STORE_DIR = Path(
    os.environ.get("LM_TRAINING_STORE") or (core.REPO_ROOT / "data" / "output" / "training")
).expanduser()

#: Seconds a fitting call may spend before the sandbox kills the child.
TRAIN_TIMEOUT = float(os.environ.get("LM_TRAINING_TIMEOUT") or core.INVOKE_TIMEOUT)
#: Background workers that execute training jobs.
TRAIN_WORKERS = max(1, int(os.environ.get("LM_TRAINING_WORKERS") or 1))
#: Maximum number of finished jobs persisted to ``jobs.json``.
MAX_PERSISTED = max(1, int(os.environ.get("LM_TRAINING_MAX_PERSISTED") or 500))
#: CPU seconds a training child may consume before the kernel sends ``SIGXCPU``
#: (``LM_TRAINING_CPU``).  ``0`` (the default) disables the limit: the
#: wall-clock :data:`TRAIN_TIMEOUT` already bounds the job, while the playground
#: cap (30 s by default) kills multi-threaded TensorFlow long before its
#: wall-clock budget because the kernel counts CPU time across every thread.
TRAIN_CPU_SECONDS = max(0, int(os.environ.get("LM_TRAINING_CPU") or 0))

#: Wall-clock limit of one hold-out + forecast analysis request
#: (``LM_TRAINING_SERIES_TIMEOUT``).
SERIES_ANALYSIS_TIMEOUT = float(os.environ.get("LM_TRAINING_SERIES_TIMEOUT") or 180.0)

#: Method names that fit a model, in the order the catalogue prefers them.
FIT_METHODS = ("fit", "train", "fit_transform", "fit_predict", "fit_predict_transform")

#: Metrics offered by the training UI for target-based stopping / LR control.
TARGET_METRICS = (
    "loss",
    "val_loss",
    "accuracy",
    "val_accuracy",
    "mae",
    "val_mae",
    "mse",
    "val_mse",
    "root_mean_squared_error",
    "val_root_mean_squared_error",
    "r2",
    "val_r2",
    "r2_score",
    "val_r2_score",
    "mape",
    "val_mape",
    "mean_absolute_percentage_error",
    "val_mean_absolute_percentage_error",
    "precision",
    "val_precision",
    "recall",
    "val_recall",
    "f1",
    "val_f1",
    "f1_score",
    "val_f1_score",
    "auc",
    "val_auc",
    "kappa",
    "val_kappa",
)

#: Metrics compiled into a Keras classifier by default.  ``kappa`` is Cohen's
#: kappa, which is more informative than raw accuracy on imbalanced targets.
CLASSIFICATION_METRICS = ("accuracy", "precision", "recall", "f1_score", "auc", "kappa")

#: Metrics compiled into a Keras regressor by default (MAPE stays opt-in).
REGRESSION_METRICS = ("mae", "mse", "root_mean_squared_error", "r2_score")

#: Actions available for a target metric control.
TARGET_ACTIONS = ("stop", "reduce_lr", "both")

#: Supported input-data normalizations.  Targets (``y``) are never changed.
NORMALIZATIONS = ("none", "standard", "minmax", "minmax_symmetric", "detrend_minmax")

#: Method arguments that contain training features (not targets).
NORMALIZABLE_ARGUMENTS = ("x", "X", "datapoints")

#: Framework base classes whose inherited ``fit`` is not part of the AST catalogue.
FRAMEWORK_MODEL_BASES = frozenset({"Model"})

#: Arguments exposed by the server-side Keras ``fit`` adapter.
FRAMEWORK_FIT_PARAMETERS: Tuple[Dict[str, Any], ...] = (
    {
        "name": "x",
        "type": "np.ndarray",
        "default": None,
        "required": True,
        "kind": "positional",
        "positional_only": False,
        "variadic": False,
        "description": "Datos de entrada (matriz JSON; el sandbox la convierte en ndarray).",
        "widget": "raw",
    },
    {
        "name": "y",
        "type": "np.ndarray",
        "default": None,
        "required": True,
        "kind": "positional",
        "positional_only": False,
        "variadic": False,
        "description": "Etiquetas o valores objetivo (lista/matriz JSON).",
        "widget": "raw",
    },
    {
        "name": "epochs",
        "type": "int",
        "default": "1",
        "required": False,
        "kind": "keyword_only",
        "positional_only": False,
        "variadic": False,
        "description": "Épocas de entrenamiento.",
        "widget": "int",
    },
    {
        "name": "batch_size",
        "type": "int",
        "default": "32",
        "required": False,
        "kind": "keyword_only",
        "positional_only": False,
        "variadic": False,
        "description": "Tamaño de lote.",
        "widget": "int",
    },
    {
        "name": "validation_split",
        "type": "float",
        "default": "0.0",
        "required": False,
        "kind": "keyword_only",
        "positional_only": False,
        "variadic": False,
        "description": "Fracción de datos reservada para validación.",
        "widget": "float",
    },
    {
        "name": "verbose",
        "type": "int",
        "default": "0",
        "required": False,
        "kind": "keyword_only",
        "positional_only": False,
        "variadic": False,
        "description": "Nivel de salida de Keras (0 silencioso).",
        "widget": "int",
    },
    {
        "name": "shuffle",
        "type": "bool",
        "default": "True",
        "required": False,
        "kind": "keyword_only",
        "positional_only": False,
        "variadic": False,
        "description": "Mezclar los datos en cada época.",
        "widget": "bool",
    },
)


def new_job_id() -> str:
    """Generate the unique identifier of one training job."""
    return f"trj-{uuid.uuid4().hex[:12]}"


def new_artifact_id(model_type: Optional[str] = None) -> str:
    """Generate the unique identifier of one model artifact.

    When a model type is known the identifier embeds it together with the
    UTC timestamp (``art-LinearRegression-20250612-143022-ab12``) so the
    folder name is self-describing on disk; otherwise it falls back to the
    bare random form.  The model type is sanitised to characters that are
    safe inside a URL path and a folder name.
    """
    suffix = uuid.uuid4().hex[:4]
    slug = "".join(ch if ch.isalnum() or ch in "-_" else "" for ch in str(model_type or ""))
    slug = slug.strip("-_")[:40]
    if not slug:
        return f"art-{uuid.uuid4().hex[:12]}"
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    return f"art-{slug}-{stamp}-{suffix}"


def artifact_path(artifact_id: str, directory: Optional[Path] = None) -> Path:
    """Directory that contains every file of ``artifact_id``.

    Each artifact gets its own folder so a model saved with its native
    ``save``/``save_model`` layout (a SavedModel directory, a ``.keras`` archive
    next to metadata, a pickle...) can be consumed later by Serving.
    ``directory`` lets a :class:`TrainingStore` injected with its own directory
    keep artifacts next to ``jobs.json``.
    """
    return Path(directory or STORE_DIR) / "artifacts" / artifact_id


def save_method_for(model: Dict[str, Any]) -> Tuple[str, str]:
    """Return ``(method_name, path_parameter)`` of the model's native save method."""
    if str(model.get("id") or "") == "FourierRegression":
        # ``FourierRegression.save_model`` pickles ``theta_trained``, a field the
        # denoising ``fit`` never sets; pickle the live instance instead.
        return "", ""
    for name in ("save", "save_model"):
        method = core.find_method(model, name)
        if method is None or method.get("kind") not in ("method", "static"):
            continue
        parameters = [
            parameter
            for parameter in method.get("parameters") or []
            if not parameter.get("variadic")
        ]
        if parameters:
            return name, parameters[0]["name"]
    return "", ""


def save_filename_for(model: Dict[str, Any]) -> str:
    """Filename handed to the native save method.

    ``EnsembleClassifier.save`` removes a ``.pkl`` suffix with ``str.rstrip``,
    which also strips a trailing ``l``/``k``/``p``/``.`` (``model`` becomes
    ``mode``).  A neutral name keeps the saved directory predictable without
    modifying the package.
    """
    if str(model.get("module") or "") == "likelihood.models.ensemble":
        return "bundle"
    return "model"


def save_layout_for(model: Dict[str, Any]) -> str:
    """Return a special folder layout required by the model's Serving loader."""
    if save_method_for(model)[0]:
        return ""
    for loader in model.get("loaders") or []:
        if loader.get("name") == "load" and "autoencoders" in str(loader.get("module") or ""):
            # legacy AutoClassifier.load() expects config.json + component files.
            return "components"
    return ""


def _serving_referenced_paths() -> List[Path]:
    """Artifact paths still used by Serving (do not purge those)."""
    base = Path(
        os.environ.get("LM_SERVING_STORE") or (core.REPO_ROOT / "data" / "output" / "serving")
    ).expanduser()
    references: List[Path] = []

    def collect(value: Any) -> None:
        if not isinstance(value, dict):
            return
        for key in ("path", "load_path"):
            raw = value.get(key)
            if not raw:
                continue
            try:
                references.append(Path(str(raw)).expanduser().resolve())
            except (OSError, ValueError):
                continue

    for filename, key in (("deployments.json", "deployments"), ("models.json", "models")):
        path = base / filename
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        records = data.get(key) if isinstance(data, dict) else data
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            collect(record.get("load") or {})
            collect(record.get("loaded_artifact") or {})
    return references


def remove_artifact(path: Path) -> bool:
    """Delete an artifact file or directory, returning whether it existed."""
    target = Path(path)
    try:
        if target.is_dir():
            shutil.rmtree(target)
            return True
        if target.is_file():
            target.unlink()
            return True
    except OSError:
        return False
    return False


def artifact_stats(path: Path) -> Tuple[int, List[str]]:
    """Size and relative filenames of a file or artifact directory."""
    target = Path(path)
    if target.is_file():
        try:
            return target.stat().st_size, [target.name]
        except OSError:
            return 0, []
    total = 0
    files: List[str] = []
    if not target.is_dir():
        return 0, []
    for item in sorted(target.rglob("*")):
        if not item.is_file():
            continue
        try:
            total += item.stat().st_size
        except OSError:
            continue
        files.append(str(item.relative_to(target)))
    return total, files


def artifact_parameters(parameters: Dict[str, Any]) -> Dict[str, Any]:
    """Small constructor values worth persisting for serving inference.

    Training datasets and large arrays are intentionally omitted; the artifact
    metadata only needs scalar shape/architecture values so Serving can build a
    payload example without loading the model in the API process.
    """
    kept: Dict[str, Any] = {}
    for name, value in (parameters or {}).items():
        if isinstance(value, (bool, int, float, str)) or value is None:
            kept[name] = value
    return kept


def normalization_method(raw: Any) -> str:
    """Normalize the friendly names accepted by the training UI/API."""
    value = str(raw or "none").strip().lower()
    aliases = {
        "std": "standard",
        "zscore": "standard",
        "z-score": "standard",
        "0-1": "minmax",
        "01": "minmax",
        "min-max": "minmax",
        "zero-one": "minmax",
        "-1-1": "minmax_symmetric",
        "minus-one-one": "minmax_symmetric",
        "symmetric": "minmax_symmetric",
        "detrend": "detrend_minmax",
        "data_scaler": "detrend_minmax",
        "datascaler": "detrend_minmax",
    }
    value = aliases.get(value, value)
    if value not in NORMALIZATIONS:
        raise core.ValidationError(
            "El campo 'normalization' debe ser none, standard, minmax, "
            "minmax_symmetric o detrend_minmax"
        )
    return value


def _numeric_column(values: List[Any]) -> List[float]:
    """Validate one numeric column and return its finite float values."""
    numbers: List[float] = []
    for value in values:
        if isinstance(value, bool) or value is None:
            raise core.ValidationError(
                "La normalización requiere datos numéricos en x/y/datapoints"
            )
        item = getattr(value, "item", None)
        if callable(item):
            try:
                value = item()
            except (TypeError, ValueError):
                pass
        if isinstance(value, str):
            try:
                value = float(value.strip())
            except ValueError as exc:
                raise core.ValidationError(
                    "La normalización requiere datos numéricos en x/y/datapoints"
                ) from exc
        if not isinstance(value, (int, float)):
            raise core.ValidationError(
                "La normalización requiere datos numéricos en x/y/datapoints"
            )
        number = float(value)
        if not math.isfinite(number):
            raise core.ValidationError(
                "La normalización requiere valores finitos en x/y/datapoints"
            )
        numbers.append(number)
    return numbers


def _detrend_values(values: List[float]) -> List[float]:
    """Subtract the least-squares line from one sequence."""
    count = len(values)
    if count < 2:
        return list(values)
    mean_x = (count - 1) / 2.0
    mean_y = sum(values) / count
    denominator = sum((index - mean_x) ** 2 for index in range(count))
    if denominator == 0:
        return list(values)
    slope = (
        sum((index - mean_x) * (value - mean_y) for index, value in enumerate(values)) / denominator
    )
    intercept = mean_y - slope * mean_x
    return [value - (slope * index + intercept) for index, value in enumerate(values)]


def _scale_column(values: List[Any], method: str) -> Tuple[List[float], Dict[str, Any]]:
    """Scale one numeric column and return the metadata needed to invert it."""
    numbers = _numeric_column(values)
    if method == "detrend_minmax":
        numbers = _detrend_values(numbers)
        method = "minmax_symmetric"
    if method == "none" or not numbers:
        return numbers, {"method": "none"}
    minimum = min(numbers)
    maximum = max(numbers)
    if method == "standard":
        mean = sum(numbers) / len(numbers)
        variance = sum((value - mean) ** 2 for value in numbers) / len(numbers)
        std = math.sqrt(variance)
        if std == 0:
            std = 1.0
        return [(value - mean) / std for value in numbers], {
            "method": "standard",
            "mean": mean,
            "std": std,
        }
    span = maximum - minimum
    stats: Dict[str, Any] = {"method": method, "min": minimum, "max": maximum}
    if span == 0:
        return [0.0 for _ in numbers], stats
    if method == "minmax":
        return [(value - minimum) / span for value in numbers], stats
    return [2.0 * (value - minimum) / span - 1.0 for value in numbers], stats


def _normalise_column(values: List[Any], method: str) -> List[float]:
    """Scale one numeric column with the selected normalization."""
    return _scale_column(values, method)[0]


def _scale_value(value: Any, method: str) -> Tuple[Any, Dict[str, Any]]:
    """Scale a flat sequence or a rectangular matrix, returning scaler metadata."""
    if method == "none" or not isinstance(value, list) or not value:
        return value, {"method": "none"}
    if all(not isinstance(item, (list, tuple)) for item in value):
        return _scale_column(value, method)
    rows: List[List[Any]] = []
    for row in value:
        if not isinstance(row, (list, tuple)):
            raise core.ValidationError(
                "La normalización espera una matriz rectangular en x/y/datapoints"
            )
        rows.append(list(row))
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise core.ValidationError(
            "La normalización espera una matriz rectangular en x/y/datapoints"
        )
    columns: List[List[float]] = []
    stats: List[Dict[str, Any]] = []
    for index in range(width):
        scaled, column_stats = _scale_column([row[index] for row in rows], method)
        columns.append(scaled)
        stats.append(column_stats)
    scaled_rows = [[columns[index][row] for index in range(width)] for row in range(len(rows))]
    return scaled_rows, {"method": method, "columns": stats}


def _normalise_value(value: Any, method: str) -> Any:
    """Normalize a flat sequence or a rectangular matrix of features."""
    return _scale_value(value, method)[0]


def _normalise_datapoints(value: Any, method: str) -> Any:
    """Normalize a flat sequence or every series row of a ``datapoints`` matrix.

    ``FourierRegression`` receives ``(series, points)``; scaling each column
    would mix different series at the same time step and turns a single series
    into zeros.  Rows are the series, so each one is scaled independently.
    """
    if not isinstance(value, list) or not value:
        return value
    if all(not isinstance(item, (list, tuple)) for item in value):
        return _normalise_column(value, method)
    rows: List[List[float]] = []
    for row in value:
        if not isinstance(row, (list, tuple)):
            raise core.ValidationError(
                "La normalización espera una matriz rectangular en datapoints"
            )
        rows.append(_normalise_column(list(row), method))
    return rows


def apply_normalization(
    arguments: Dict[str, Any], parameters: Dict[str, Any], method: str
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return copies of the feature arguments/parameters after scaling.

    ``y`` is deliberately excluded here: :func:`apply_target_normalization`
    scales a regression target only after the caller has resolved the task, so
    classification labels stay as integer codes.  A ``datapoints`` matrix is
    scaled per series row (``FourierRegression``), while ``x``/``X`` matrices
    are scaled per feature column.
    """
    if method == "none":
        return dict(arguments), dict(parameters)
    normalized_args = dict(arguments)
    normalized_params = dict(parameters)
    for name in NORMALIZABLE_ARGUMENTS:
        normalise = _normalise_datapoints if name == "datapoints" else _normalise_value
        if name in normalized_args:
            normalized_args[name] = normalise(normalized_args[name], method)
        if name in normalized_params:
            normalized_params[name] = normalise(normalized_params[name], method)
    return normalized_args, normalized_params


#: Values of ``target_normalization`` that reuse the feature method on regression.
TARGET_NORMALIZATION_AUTO = ("", "auto", "same", "feature")


def target_normalization_method(raw: Any, task: str, feature_method: str) -> str:
    """Resolve the optional target scaling; only regression targets are scaled.

    ``auto`` (the default) reuses the feature normalization when the resolved
    task is a regression, and does nothing for classification labels (which are
    integer codes, not a continuous quantity).
    """
    task_name = str(task or "").strip().lower()
    value = str(raw or "").strip().lower()
    if value in TARGET_NORMALIZATION_AUTO:
        if task_name == "regression" and feature_method == "detrend_minmax":
            # A detrended target cannot be inverted with the stored min/max.
            method = "none"
        else:
            method = feature_method if task_name == "regression" else "none"
    else:
        method = normalization_method(value)
        if method == "detrend_minmax":
            raise core.ValidationError(
                "La normalización de y no admite detrend_minmax; usa "
                "standard, minmax, minmax_symmetric o none"
            )
    if task_name == "classification" and method != "none":
        raise core.ValidationError(
            "La normalización de y solo está disponible para problemas de regresión"
        )
    return method


def apply_target_normalization(
    arguments: Dict[str, Any], method: str, name: str = "y"
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Scale the regression target (``name``) and return the scaler metadata.

    Classification labels are integer codes, so callers must resolve ``method``
    to ``none`` for a classification task before calling this helper.  The
    metadata is persisted in ``artifact.json`` so predictions can be mapped back
    to the original target units.  ``name`` matches the spelling of the fit
    method (``y`` for the Keras adapter, ``Y`` for a capitalised estimator).
    """
    if method == "none" or name not in arguments:
        return dict(arguments), {}
    normalized = dict(arguments)
    normalized[name], stats = _scale_value(normalized[name], method)
    return normalized, stats


def supports_framework_fit(model: Dict[str, Any]) -> bool:
    """Whether ``model`` inherits a framework ``fit`` missing from the AST catalogue.

    ``model_catalog`` only merges methods inherited from classes inside the
    ``likelihood`` package, so ``keras.Model.fit`` never appears in
    ``model["methods"]``.  The training layer adds a small adapter for those
    models instead of modifying the package.
    """
    bases = {str(base or "").split(".")[-1] for base in model.get("bases") or []}
    return bool(bases & FRAMEWORK_MODEL_BASES) and str(model.get("module") or "").startswith(
        "likelihood.models"
    )


def framework_fit_method(model: Dict[str, Any]) -> Dict[str, Any]:
    """Synthetic catalogue entry for the inherited Keras ``fit`` method."""
    return {
        "name": "fit",
        "signature": "fit(x, y, epochs=1, batch_size=32, validation_split=0.0, verbose=0, shuffle=True)",
        "description": (
            "Entrena el modelo Keras con el compilador por defecto del servidor "
            "(optimizer/loss/metrics) o con el objeto 'compile' del job."
        ),
        "parameters": [dict(parameter) for parameter in FRAMEWORK_FIT_PARAMETERS],
        "kind": "method",
        "decorators": [],
        "inherited": False,
        "framework": "keras",
    }


def training_fit_method(model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the declared fitting method or the Keras adapter, if any."""
    for name in FIT_METHODS:
        method = core.find_method(model, name)
        if method is not None:
            return method
    if supports_framework_fit(model):
        return framework_fit_method(model)
    return None


def fit_method_name(model: Dict[str, Any]) -> str:
    """Name of the fitting method declared by ``model`` (``fit`` if none matches)."""
    method = training_fit_method(model)
    return method["name"] if method else "fit"


def resolve_fit_method_name(model: Dict[str, Any], requested: str = "") -> str:
    """Map the generic ``fit``/empty request onto the fitting method of ``model``."""
    cleaned = str(requested or "").strip()
    if cleaned and (cleaned.lower() != "fit" or core.find_method(model, cleaned) is not None):
        return cleaned
    return fit_method_name(model)


def default_compile_options(model: Dict[str, Any], parameters: Dict[str, Any]) -> Dict[str, Any]:
    """Conservative Keras compile options for a framework ``fit``.

    Classification logs accuracy, precision, recall, F1, AUC and Cohen's kappa.
    Regression uses ``mse`` as the loss and logs ``mae``, ``mse``,
    ``root_mean_squared_error`` and ``r2_score`` by default.  MAPE
    (``mean_absolute_percentage_error``) remains an explicit opt-in because it
    needs strictly positive targets.
    """
    activation = str(parameters.get("classifier_activation") or "").strip().lower()
    classes = parameters.get("num_classes")
    if activation == "sigmoid" and classes == 1:
        return {
            "optimizer": "adam",
            "loss": "binary_crossentropy",
            "metrics": list(CLASSIFICATION_METRICS),
        }
    if activation in ("softmax", "sigmoid") and isinstance(classes, int) and classes > 1:
        return {
            "optimizer": "adam",
            "loss": "sparse_categorical_crossentropy",
            "metrics": list(CLASSIFICATION_METRICS),
        }
    return {"optimizer": "adam", "loss": "mse", "metrics": list(REGRESSION_METRICS)}


def resolve_compile_options(
    model: Dict[str, Any], parameters: Dict[str, Any], raw: Any
) -> Dict[str, Any]:
    """Merge the request's ``compile`` object with the server defaults.

    ``learning_rate`` is accepted as a convenience and validated here; the
    sandbox turns it into an optimizer instance because Keras' ``compile`` does
    not take a ``learning_rate`` keyword.
    """
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise core.ValidationError("El campo 'compile' debe ser un objeto")
    options = default_compile_options(model, parameters)
    options.update(raw)
    optimizer = options.get("optimizer")
    if optimizer is not None and not isinstance(optimizer, (str, dict)):
        raise core.ValidationError("El campo 'compile.optimizer' debe ser un nombre o un objeto")
    if isinstance(optimizer, str) and not optimizer.strip():
        options.pop("optimizer", None)
    learning_rate = options.get("learning_rate")
    if learning_rate is not None:
        if isinstance(learning_rate, bool):
            raise core.ValidationError("El campo 'compile.learning_rate' debe ser un número")
        try:
            learning_rate = float(learning_rate)
        except (TypeError, ValueError) as exc:
            raise core.ValidationError(
                "El campo 'compile.learning_rate' debe ser un número"
            ) from exc
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise core.ValidationError("El campo 'compile.learning_rate' debe ser mayor que 0")
        options["learning_rate"] = learning_rate
    return options


def normalize_training_control(raw: Any) -> Dict[str, Any]:
    """Validate the optional target-metric control of a Keras fit job.

    ``action`` may be ``stop`` (EarlyStopping at ``value``), ``reduce_lr``
    (ReduceLROnPlateau) or ``both``.  An empty control is allowed and means no
    callback is added.
    """
    if raw is None or raw == {}:
        return {}
    if not isinstance(raw, dict):
        raise core.ValidationError("El campo 'control' debe ser un objeto")
    metric = str(raw.get("metric") or raw.get("monitor") or "").strip()
    if not metric:
        return {}
    action = str(raw.get("action") or "stop").strip().lower()
    action = {"early_stopping": "stop", "reduce": "reduce_lr"}.get(action, action)
    if action not in TARGET_ACTIONS:
        raise core.ValidationError(
            "El campo 'control.action' debe ser 'stop', 'reduce_lr' o 'both'"
        )
    mode = str(raw.get("mode") or "auto").strip().lower()
    if mode not in ("auto", "min", "max"):
        raise core.ValidationError("El campo 'control.mode' debe ser auto, min o max")

    def _optional_float(name: str, value: Any) -> Optional[float]:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise core.ValidationError(f"El campo 'control.{name}' debe ser un número")
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise core.ValidationError(f"El campo 'control.{name}' debe ser un número") from exc

    def _float_value(
        name: str, value: Any, default: float, *, minimum: Optional[float] = None
    ) -> float:
        parsed = _optional_float(name, value)
        result = default if parsed is None else parsed
        if minimum is not None and result < minimum:
            raise core.ValidationError(f"El campo 'control.{name}' debe ser >= {minimum:g}")
        return result

    def _int_value(name: str, value: Any, default: int, *, minimum: int = 0) -> int:
        if value is None or value == "":
            return default
        if isinstance(value, bool):
            raise core.ValidationError(f"El campo 'control.{name}' debe ser un entero")
        try:
            result = int(value)
        except (TypeError, ValueError) as exc:
            raise core.ValidationError(f"El campo 'control.{name}' debe ser un entero") from exc
        if result < minimum:
            raise core.ValidationError(f"El campo 'control.{name}' debe ser >= {minimum}")
        return result

    value = _optional_float("value", raw.get("value", raw.get("target")))
    if action in ("stop", "both") and value is None:
        raise core.ValidationError(
            "El campo 'control.value' es obligatorio cuando la acción detiene el entrenamiento"
        )
    factor = _float_value("factor", raw.get("factor"), 0.5, minimum=0.000001)
    if factor >= 1:
        raise core.ValidationError("El campo 'control.factor' debe ser menor que 1")
    patience = _int_value("patience", raw.get("patience"), 3)
    min_delta = _float_value("min_delta", raw.get("min_delta"), 0.0, minimum=0.0)
    min_lr = _float_value("min_lr", raw.get("min_lr"), 0.000001, minimum=0.0)
    max_epochs = _int_value("max_epochs", raw.get("max_epochs", raw.get("epochs")), 50, minimum=1)
    return {
        "metric": metric,
        "mode": mode,
        "action": action,
        "value": value,
        "patience": patience,
        "min_delta": min_delta,
        "factor": factor,
        "min_lr": min_lr,
        "max_epochs": max_epochs,
        "restore_best_weights": bool(raw.get("restore_best_weights", False)),
    }


#: Curated examples for the framework models whose training objective is obvious.
EXAMPLE_JOBS: Dict[str, Dict[str, Any]] = {
    "AutoClassifier": {
        "method": "fit",
        "name": "AutoClassifier · clasificación",
        "label": "Clasificación",
        "note": (
            "x: 12 filas × 4 variables; y: 3 clases (0, 1, 2). "
            "Con un dataset cargado, X/Y salen del dataset."
        ),
        "parameters": {
            "input_shape_parm": 4,
            "num_classes": 3,
            "units": 8,
            "activation": "relu",
            "classifier_activation": "softmax",
            "num_layers": 1,
        },
        "arguments": {
            "x": [
                [0.1, 0.2, 0.3, 0.4],
                [0.2, 0.1, 0.4, 0.3],
                [0.3, 0.4, 0.1, 0.2],
                [0.4, 0.3, 0.2, 0.1],
                [0.5, 0.2, 0.1, 0.3],
                [0.2, 0.5, 0.3, 0.1],
                [0.1, 0.3, 0.5, 0.2],
                [0.3, 0.1, 0.2, 0.5],
                [0.4, 0.2, 0.5, 0.1],
                [0.2, 0.4, 0.1, 0.5],
                [0.5, 0.1, 0.4, 0.2],
                [0.1, 0.5, 0.2, 0.4],
            ],
            "y": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
            "epochs": 2,
            "batch_size": 4,
        },
        "compile": {
            "optimizer": "adam",
            "loss": "sparse_categorical_crossentropy",
            "metrics": list(CLASSIFICATION_METRICS),
        },
    },
    "EnsembleClassifier": {
        "method": "fit",
        "name": "EnsembleClassifier · clasificación",
        "label": "Clasificación",
        "note": (
            "X: 12 filas × 4 variables; y: 3 clases (0, 1, 2); 2 modelos × 2 épocas. "
            "Con un dataset cargado, X/Y salen del dataset."
        ),
        "parameters": {
            "n_models": 2,
            "param_ranges": {"units": [8], "num_layers": [1]},
            "voting_method": "soft",
        },
        "arguments": {
            "X": [
                [0.1, 0.2, 0.3, 0.4],
                [0.2, 0.1, 0.4, 0.3],
                [0.3, 0.4, 0.1, 0.2],
                [0.4, 0.3, 0.2, 0.1],
                [0.5, 0.2, 0.1, 0.3],
                [0.2, 0.5, 0.3, 0.1],
                [0.1, 0.3, 0.5, 0.2],
                [0.3, 0.1, 0.2, 0.5],
                [0.4, 0.2, 0.5, 0.1],
                [0.2, 0.4, 0.1, 0.5],
                [0.5, 0.1, 0.4, 0.2],
                [0.1, 0.5, 0.2, 0.4],
            ],
            "y": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
            "epochs": 2,
            "batch_size": 4,
        },
        "compile": {},
    },
    "GANRegressor": {
        "method": "fit",
        "name": "GANRegressor · regresión",
        "label": "Regresión",
        "note": "x: 8 filas × 3 variables; y: 8 valores continuos.",
        "parameters": {
            "input_shape_parm": 3,
            "output_shape_parm": 1,
            "num_neurons": 8,
            "depth": 2,
            "dropout": 0.0,
        },
        "arguments": {
            "x": [
                [0.1, 0.2, 0.3],
                [0.2, 0.4, 0.1],
                [0.3, 0.1, 0.5],
                [0.4, 0.3, 0.2],
                [0.5, 0.2, 0.4],
                [0.2, 0.5, 0.3],
                [0.3, 0.4, 0.1],
                [0.1, 0.3, 0.5],
            ],
            "y": [[0.5], [0.7], [0.6], [0.8], [0.4], [0.9], [0.55], [0.65]],
            "epochs": 2,
            "batch_size": 4,
        },
        "compile": {"optimizer": "adam", "loss": "mse", "metrics": list(REGRESSION_METRICS)},
    },
}


def training_example(model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return a ready-to-run example payload for ``model``, when available."""
    if core.unsupported_parameters(model):
        return None
    fit = training_fit_method(model)
    if fit is None:
        return None
    curated = EXAMPLE_JOBS.get(model["id"])
    if curated:
        example = copy.deepcopy(curated)
        example["method"] = fit["name"]
        return example
    try:
        parameters = core.constructor_samples(model)
        arguments = core.sample_arguments(model, fit, parameters)
    except (core.APIError, TypeError, ValueError):
        return None
    return {
        "method": fit["name"],
        "name": f"{model['id']} · ejemplo",
        "label": "",
        "note": "",
        "parameters": parameters,
        "arguments": arguments,
        "compile": {},
    }


def xy_argument_names(method: Dict[str, Any]) -> Tuple[str, str]:
    """Names ``method`` uses for the feature matrix and the targets.

    The Keras adapter follows the lowercase ``x``/``y`` convention, but classic
    estimators such as ``EnsembleClassifier.fit(X, y)`` keep the scikit-learn
    capitalisation.  The dataset builder and the cross-validation splitter use
    this helper so the generated arguments always match the declared method.
    """
    names = {
        parameter["name"]
        for parameter in method.get("parameters") or []
        if not parameter.get("variadic")
    }
    features = "X" if "X" in names and "x" not in names else "x"
    targets = "Y" if "Y" in names and "y" not in names else "y"
    return features, targets


def training_dataset_mode(model: Dict[str, Any]) -> str:
    """How a dataset maps onto ``model``: ``xy``, ``datapoints`` or ``generic``."""
    fit = training_fit_method(model)
    if fit is None:
        return "generic"
    x_name, y_name = xy_argument_names(fit)
    names = {parameter["name"] for parameter in fit.get("parameters") or []}
    if x_name in names and y_name in names:
        return "xy"
    if any(parameter.get("name") == "datapoints" for parameter in model.get("parameters") or []):
        return "datapoints"
    return "generic"


#: Models whose ``datapoints`` constructor accepts a ``(series, points)`` matrix.
SERIES_MATRIX_MODELS = frozenset({"FourierRegression"})


def training_series_mode(model: Dict[str, Any]) -> str:
    """``matrix`` for multi-series forecasting models, ``sequence`` otherwise.

    ``FourierRegression`` denoises/forecasts every row of its ``datapoints``
    matrix; ``Arima`` keeps the original flat sequence.
    """
    if training_dataset_mode(model) != "datapoints":
        return ""
    return "matrix" if str(model.get("id") or "") in SERIES_MATRIX_MODELS else "sequence"


def training_dataset_task(model: Dict[str, Any]) -> str:
    """The task implied by a curated example, if the model has one."""
    example = training_example(model) or {}
    label = str(example.get("label") or "").lower()
    if label.startswith("clas"):
        return "classification"
    if label.startswith("regres"):
        return "regression"
    return "auto"


def _atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically (readers never see a half file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def method_name_hint(model: Dict[str, Any]) -> bool:
    """Whether ``model`` declares a ``score``-like method (UI hint only)."""
    for method in model.get("methods") or []:
        if str(method.get("name") or "").lower() in ("score", "score_samples"):
            return True
    return False


def _series_metrics(actual: Sequence[Any], predicted: Sequence[Any]) -> Dict[str, Any]:
    """Error metrics of a hold-out window (ignores non-finite pairs)."""
    pairs = []
    for truth, forecast in zip(actual, predicted):
        try:
            truth = float(truth)
            forecast = float(forecast)
        except (TypeError, ValueError):
            continue
        if math.isfinite(truth) and math.isfinite(forecast):
            pairs.append((truth, forecast))
    if not pairs:
        return {"points": 0, "rmse": None, "mae": None, "mape": None}
    errors = [truth - forecast for truth, forecast in pairs]
    rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
    mae = sum(abs(error) for error in errors) / len(errors)
    percentages = [
        abs(error / truth) * 100.0 for (truth, _), error in zip(pairs, errors) if truth != 0
    ]
    mape = sum(percentages) / len(percentages) if percentages else None
    return {
        "points": len(pairs),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "mape": None if mape is None else round(mape, 4),
    }


class TrainingStore:
    """Training job registry, artifact store and job executor."""

    def __init__(self, directory: Optional[Path] = None) -> None:
        self.directory = Path(directory or STORE_DIR)
        self.jobs_path = self.directory / "jobs.json"
        self.artifacts_dir = self.directory / "artifacts"
        self._lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self.datasets = training_datasets.DatasetStore()
        # ``analyse_series`` refits in a throw-away child and never writes the
        # fit artifact.  Cache both complete results and the split-independent
        # full-history forecast so moving the validation slider does not redo
        # that work.
        self._series_results: Dict[str, Dict[str, Any]] = {}
        self._series_result_order: List[str] = []
        self._series_forecasts: Dict[str, Dict[str, Any]] = {}
        self._series_forecast_order: List[str] = []
        self._executor = ThreadPoolExecutor(
            max_workers=TRAIN_WORKERS, thread_name_prefix="lm-training"
        )
        self._load()

    # -- lifecycle -----------------------------------------------------------

    def shutdown(self) -> None:
        """Stop accepting new work (called from the app lifespan)."""
        self._executor.shutdown(wait=False)

    def _purge_orphan_artifacts_locked(self) -> List[str]:
        """Remove artifact folders that no persisted job references anymore.

        Older overwrite versions created a new artifact folder and left the
        previous one unreferenced.  Deleting the job removed only its current
        path, so those old folders kept appearing in the Serving file browser.
        Only ``art-*`` and hidden staging/backup folders are considered.
        """
        root = self.artifacts_dir
        if not root.is_dir():
            return []
        referenced_ids = set()
        referenced_paths = []
        for job in self._jobs.values():
            artifact = job.get("artifact")
            if not isinstance(artifact, dict):
                continue
            if artifact.get("artifact_id"):
                referenced_ids.add(str(artifact["artifact_id"]))
            for key in ("path", "load_path", "metadata_path"):
                value = artifact.get(key)
                if not value:
                    continue
                try:
                    referenced_paths.append(Path(str(value)).expanduser().resolve())
                except (OSError, ValueError):
                    continue
        referenced_paths.extend(_serving_referenced_paths())
        removed: List[str] = []
        try:
            children = list(root.iterdir())
        except OSError:
            return removed
        for child in children:
            if not child.is_dir():
                continue
            name = child.name
            if not (name.startswith("art-") or name.startswith(".")):
                continue
            if name in referenced_ids:
                continue
            try:
                resolved = child.resolve()
            except (OSError, ValueError):
                continue
            if any(
                path == resolved or path.is_relative_to(resolved) or resolved.is_relative_to(path)
                for path in referenced_paths
            ):
                continue
            if remove_artifact(child):
                removed.append(name)
        return removed

    def _load(self) -> None:
        if not self.jobs_path.is_file():
            with self._lock:
                self._purge_orphan_artifacts_locked()
            return
        try:
            with open(self.jobs_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            LOGGER.warning("No se pudo leer %s: %s", self.jobs_path, "error de lectura")
            return
        records = data.get("jobs") if isinstance(data, dict) else data
        if not isinstance(records, list):
            return
        for record in records:
            if not isinstance(record, dict) or not record.get("id") and not record.get("job_id"):
                continue
            job = self._normalise_record(record)
            if job["status"] in ("pending", "running"):
                # No worker survived the restart: the job never finished.
                job["status"] = "failed"
                job["error"] = (
                    "El servidor se reinició mientras el entrenamiento se estaba ejecutando"
                )
                job["updated_at"] = iso()
                job["log"].append({"at": iso(), "level": "error", "message": job["error"]})
            self._jobs[job["job_id"]] = job
        with self._lock:
            removed = self._purge_orphan_artifacts_locked()
        if removed:
            LOGGER.info("Eliminados %d artefactos huérfanos: %s", len(removed), ", ".join(removed))

    @staticmethod
    def _normalise_record(record: Dict[str, Any]) -> Dict[str, Any]:
        """Fill the fields a job persisted by an older version may miss."""
        return {
            "job_id": str(record.get("id") or record.get("job_id") or new_job_id()),
            "kind": str(record.get("kind") or "fit"),
            "status": str(record.get("status") or "failed"),
            "name": str(record.get("name") or ""),
            "model_id": str(record.get("model_id") or ""),
            "model_name": str(record.get("model_name") or record.get("model_id") or ""),
            "method": str(record.get("method") or ""),
            "arguments": dict(record.get("arguments") or {}),
            "parameters": dict(record.get("parameters") or {}),
            "compile": dict(record.get("compile") or {}),
            "control": dict(record.get("control") or {}),
            "cross_validation": dict(record.get("cross_validation") or {}),
            "normalization": str(record.get("normalization") or "none"),
            "target_normalization": dict(record.get("target_normalization") or {}),
            "adapter": str(record.get("adapter") or ""),
            "dataset": dict(record.get("dataset") or {}) or None,
            "timeout_seconds": float(record.get("timeout_seconds") or TRAIN_TIMEOUT),
            "attempts": int(record.get("attempts") or 0),
            "created_at": str(record.get("created_at") or iso()),
            "started_at": record.get("started_at"),
            "finished_at": record.get("finished_at"),
            "elapsed": record.get("elapsed"),
            "compute_seconds": record.get("compute_seconds"),
            "error": str(record.get("error") or ""),
            "error_detail": str(record.get("error_detail") or ""),
            "result_type": record.get("result_type"),
            "result_repr": record.get("result_repr"),
            "result": record.get("result"),
            "instance": dict(record.get("instance") or {}),
            "artifact": record.get("artifact"),
            "log": list(record.get("log") or []),
            "updated_at": str(record.get("updated_at") or record.get("created_at") or iso()),
        }

    def _persist_locked(self) -> None:
        """Persist the job registry atomically (oldest finished jobs dropped)."""
        records = sorted(self._jobs.values(), key=lambda job: job["created_at"])
        if len(records) > MAX_PERSISTED:
            records = records[-MAX_PERSISTED:]
        try:
            _atomic_write(
                self.jobs_path,
                json.dumps({"version": 1, "jobs": records}, ensure_ascii=False, indent=2),
            )
        except OSError:
            LOGGER.warning("No se pudo persistir %s", self.jobs_path)

    # -- job registry --------------------------------------------------------

    def start(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Validate ``spec`` and register a training job that runs in the background.

        ``kind`` is ``fit`` (default; builds the constructor and calls the fitting
        method, which defaults to the first ``fit``/``train`` method declared by
        the model) or ``evaluate`` (loads an artifact when one is given and runs a
        scoring method).  The returned job has ``status == "pending"``; poll
        ``GET /api/training/jobs/<job_id>`` for the outcome.
        """
        spec = dict(spec or {})
        kind = str(spec.get("kind") or "fit").strip().lower()
        if kind not in ("fit", "evaluate"):
            raise core.ValidationError("El campo 'kind' debe ser 'fit' o 'evaluate'")
        if kind != "fit" and (spec.get("cross_validation") or spec.get("cv")):
            raise core.ValidationError(
                "La validación cruzada solo está disponible para jobs de tipo 'fit'"
            )
        model_id = str(spec.get("model_id") or "").strip()
        if not model_id:
            raise core.ValidationError("El campo 'model_id' es obligatorio")
        model = self._find_model(model_id)
        compile_options: Dict[str, Any] = {}
        control: Dict[str, Any] = {}
        cv_options: Dict[str, Any] = {}
        normalization = "none"
        target_normalization: Dict[str, Any] = {}
        dataset_meta: Optional[Dict[str, Any]] = None
        dataset_args: Dict[str, Any] = {}
        dataset_params: Dict[str, Any] = {}
        if kind == "fit":
            method_name = resolve_fit_method_name(model, str(spec.get("method") or ""))
            dataset_spec = spec.get("dataset")
            if dataset_spec:
                dataset_args, dataset_params, dataset_meta = self._dataset_values(
                    model, dataset_spec, method_name
                )
                raw_arguments = spec.get("arguments", spec.get("args")) or {}
                raw_parameters = spec.get("parameters", spec.get("params")) or {}
                if not isinstance(raw_arguments, dict):
                    raise core.ValidationError("El campo 'arguments' debe ser un objeto")
                if not isinstance(raw_parameters, dict):
                    raise core.ValidationError("El campo 'parameters' debe ser un objeto")
                validation_spec = dict(spec)
                validation_spec["arguments"] = {**raw_arguments, **dataset_args}
                validation_spec["parameters"] = {**raw_parameters, **dataset_params}
            else:
                validation_spec = spec
            method, arguments, parameters = self._prepare_invocation(
                model, validation_spec, method_name
            )
            normalization = normalization_method(spec.get("normalization"))
            arguments, parameters = apply_normalization(arguments, parameters, normalization)
            task = (
                str((dataset_meta or {}).get("task") or "")
                if dataset_meta
                else training_dataset_task(model)
            )
            target_method = target_normalization_method(
                spec.get("target_normalization"), task, normalization
            )
            _, target_name = xy_argument_names(method)
            if target_method != "none":
                arguments, target_stats = apply_target_normalization(
                    arguments, target_method, target_name
                )
                if target_stats:
                    target_normalization = {"method": target_method, **target_stats}
            if method["name"].lower() in ("save", "load", "load_model", "save_model"):
                raise core.ValidationError(
                    f'El método "{method["name"]}" guarda o carga un modelo; '
                    "usa fit/train para entrenar."
                )
            if method.get("framework") == "keras":
                compile_options = resolve_compile_options(
                    model,
                    parameters,
                    spec.get("compile", spec.get("compile_options")),
                )
                control = normalize_training_control(spec.get("control"))
                raw_cv = spec.get("cross_validation", spec.get("cv"))
                if raw_cv:
                    if not dataset_meta or dataset_meta.get("mode") != "xy":
                        raise core.ValidationError(
                            "La validación cruzada requiere un dataset en modo 'xy' (X + Y)"
                        )
                    cv_options = cross_validation.normalise_options(raw_cv)
                    rows = int(dataset_meta.get("rows") or len(arguments.get(target_name) or []))
                    if rows < cv_options["folds"]:
                        raise core.ValidationError(
                            "El dataset tiene %d filas y se piden %d folds; reduce los folds"
                            % (rows, cv_options["folds"])
                        )
                    raw_input_arguments = spec.get("arguments", spec.get("args")) or {}
                    if (
                        isinstance(raw_input_arguments, dict)
                        and "validation_data" in raw_input_arguments
                    ):
                        raise core.ValidationError(
                            "No se puede combinar 'cross_validation' con "
                            "'arguments.validation_data'"
                        )
            elif spec.get("control") or spec.get("cross_validation") or spec.get("cv"):
                raise core.ValidationError(
                    "El control por métrica objetivo y la validación cruzada solo están "
                    "disponibles para entrenamientos Keras con fit"
                )
        else:
            artifact_id = str(spec.get("artifact_id") or "").strip()
            # The artifact is optional: without it the model is built from the
            # constructor and the scoring method runs on that fresh instance.
            artifact = self.artifact(artifact_id) if artifact_id else None
            if artifact_id and not artifact:
                raise core.ModelNotFound(f'Artefacto no encontrado: "{artifact_id}"')
            method_name = str(spec.get("method") or "").strip()
            method, arguments, parameters = self._prepare_invocation(model, spec, method_name)
        timeout = core.requested_timeout(spec, TRAIN_TIMEOUT)
        now = iso()
        stored_arguments = dict(arguments)
        for key in dataset_args:
            stored_arguments.pop(key, None)
        if control.get("max_epochs"):
            # The target control implies a larger training budget than the
            # Keras adapter default (epochs=1), otherwise the callback would
            # never have a chance to stop later.
            stored_arguments["epochs"] = int(control["max_epochs"])
        stored_parameters = dict(parameters)
        # ``datapoints`` can be long (a whole CSV column); keep it in the
        # dataset reference and rebuild it in the worker.
        if "datapoints" in dataset_params:
            stored_parameters.pop("datapoints", None)
        with self._lock:
            job_id = new_job_id()
            job = self._normalise_record(
                {
                    "id": job_id,
                    "kind": kind,
                    "status": "pending",
                    "name": str(spec.get("name") or "").strip(),
                    "model_id": model["id"],
                    "model_name": model.get("name") or model["id"],
                    "method": method["name"],
                    "arguments": stored_arguments,
                    "parameters": stored_parameters,
                    "compile": compile_options,
                    "control": control,
                    "cross_validation": cv_options,
                    "normalization": normalization,
                    "target_normalization": target_normalization,
                    "adapter": method.get("framework") or "",
                    "dataset": dataset_meta,
                    "timeout_seconds": timeout,
                    "created_at": now,
                    "updated_at": now,
                }
            )
            if kind == "fit":
                aid = new_artifact_id(model.get("id") or "")
                job["artifact"] = {
                    "artifact_id": aid,
                    "path": str(artifact_path(aid, self.directory)),
                }
            else:
                job["artifact"] = dict(artifact) if artifact else None
            job["log"].append(
                {"at": now, "level": "info", "message": "Trabajo de entrenamiento en cola"}
            )
            self._jobs[job_id] = job
            self._persist_locked()
        self._executor.submit(self._run, job_id)
        return dict(job)

    @staticmethod
    def _training_method(model: Dict[str, Any], method_name: str) -> Dict[str, Any]:
        """Resolve a catalog method, or the synthetic Keras ``fit`` adapter."""
        try:
            return core.method_for_invocation(model, method_name)
        except core.ModelNotFound:
            if str(method_name or "").strip().lower() == "fit" and supports_framework_fit(model):
                return framework_fit_method(model)
            raise

    def _dataset_values(
        self,
        model: Dict[str, Any],
        dataset_spec: Dict[str, Any],
        method_name: str = "",
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
        """Expand a dataset reference into method arguments and constructor overrides.

        ``method_name`` selects the argument spelling: the Keras adapter uses
        ``x``/``y`` while classic estimators such as ``EnsembleClassifier.fit``
        declare ``X``/``y``.  ``sample_rows`` keeps a reproducible random sample
        of the requested size instead of every valid row.
        """
        if not isinstance(dataset_spec, dict):
            raise core.ValidationError("El campo 'dataset' debe ser un objeto")
        dataset_id = str(dataset_spec.get("dataset_id") or "").strip()
        record = self.datasets.get(dataset_id)
        if record is None:
            raise core.ModelNotFound(f'Dataset no encontrado: "{dataset_id}"')
        mode = str(dataset_spec.get("mode") or "").strip().lower()
        task = str(dataset_spec.get("task") or "auto").strip().lower()
        target = str(dataset_spec.get("target") or "").strip()
        features = dataset_spec.get("features") or []
        if not isinstance(features, list):
            raise core.ValidationError("El campo 'features' del dataset debe ser una lista")
        sample_rows = dataset_spec.get("sample_rows")
        if sample_rows in (None, ""):
            sample_rows = None
        else:
            if isinstance(sample_rows, bool):
                raise core.ValidationError("El campo 'sample_rows' del dataset debe ser un entero")
            try:
                sample_rows = int(sample_rows)
            except (TypeError, ValueError) as exc:
                raise core.ValidationError(
                    "El campo 'sample_rows' del dataset debe ser un entero"
                ) from exc
            if sample_rows < 1:
                raise core.ValidationError("El campo 'sample_rows' del dataset debe ser >= 1")
        frame = record["frame"]
        args: Dict[str, Any] = {}
        params: Dict[str, Any] = {}
        series_mode = training_series_mode(model)
        series_names: List[str] = []
        if mode == "datapoints":
            columns = dataset_spec.get("series") or []
            if not isinstance(columns, list):
                raise core.ValidationError("El campo 'series' del dataset debe ser una lista")
            columns = [str(column).strip() for column in columns if str(column).strip()]
            if not columns and target:
                columns = [target]
            if series_mode == "matrix":
                built = training_datasets.build_series(frame, columns, sample_rows)
                params = {"datapoints": built["datapoints"]}
                series_names = list(built["series"])
                summary = (
                    f"{record['name']} · {len(built['series'])} series × "
                    f"{built['rows']} puntos → {', '.join(built['series'])}"
                )
            else:
                if not columns:
                    raise core.ValidationError("Selecciona al menos una serie temporal")
                if len(columns) == 1:
                    built = training_datasets.build_datapoints(frame, columns[0], sample_rows)
                    params = {"datapoints": built["datapoints"]}
                    series_names = list(built.get("series") or columns)
                    summary = (
                        f"{record['name']} · {built['rows']} valores → "
                        f"datapoints desde '{built['target']}'"
                    )
                else:
                    built = training_datasets.build_series(frame, columns, sample_rows)
                    params = {"datapoints": built["datapoints"]}
                    series_names = list(built["series"])
                    summary = (
                        f"{record['name']} · {len(built['series'])} series × "
                        f"{built['rows']} puntos · un modelo por serie"
                    )
            if sample_rows is not None:
                summary += f" · últimos {built['rows']} puntos"
        elif mode == "xy":
            built = training_datasets.build_xy(frame, features, target, task, sample_rows)
            x_name, y_name = "x", "y"
            try:
                method = self._training_method(model, method_name or fit_method_name(model))
            except core.ModelNotFound:
                method = None
            if method is not None:
                x_name, y_name = xy_argument_names(method)
            args = {x_name: built["x"], y_name: built["y"]}
            params = training_datasets.parameter_overrides(
                model, built["features"], built["task"], built.get("classes")
            )
            summary = (
                f"{record['name']} · {built['rows']} filas · "
                f"X: {len(built['features'])} columnas → {built['target']}"
            )
            if sample_rows is not None:
                summary += f" · muestra de {built['rows']} filas"
        else:
            raise core.ValidationError("El modo del dataset debe ser 'xy' o 'datapoints'")
        meta = {
            "dataset_id": dataset_id,
            "name": record.get("name") or "",
            "source": record.get("source") or "",
            "format": record.get("format") or "",
            "mode": mode,
            "task": built.get("task") or task,
            "features": built.get("features") or [],
            "target": built.get("target") or target,
            "rows": built.get("rows") or 0,
            "available_rows": len(frame),
            "sample_rows": sample_rows,
            "series": series_names,
            "series_mode": series_mode,
            "label_column": (
                training_datasets.series_label_column(frame, series_names) if series_names else ""
            ),
            "classes": built.get("classes"),
            "summary": summary,
        }
        return args, params, meta

    def _prepare_invocation(
        self, model: Dict[str, Any], spec: Dict[str, Any], method_name: str
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        """Validate a job spec and resolve the constructor arguments.

        A training form usually starts from an empty ``parameters`` object, but
        many fit-capable models declare required constructor fields (``Arima``
        needs ``datapoints``).  Missing values fall back to the same catalog
        defaults/samples the Playground uses, so a job can be launched without
        writing JSON by hand.

        Training data is often posted inside ``arguments``; a key that names a
        constructor parameter and not a method argument (``datapoints`` for
        ``Arima.train``) is moved to ``parameters`` instead of being rejected.
        Methods that declare ``**kwargs`` (such as ``EnsembleClassifier.fit``)
        accept extra training options (``epochs``, ``batch_size``...) and forward
        them untouched.
        """
        method = self._training_method(model, method_name)
        raw_arguments = spec.get("arguments", spec.get("args"))
        if raw_arguments is None:
            raw_arguments = {}
        if not isinstance(raw_arguments, dict):
            raise core.ValidationError("El campo 'arguments' debe ser un objeto")
        raw_parameters = spec.get("parameters", spec.get("params"))
        if raw_parameters is None:
            raw_parameters = {}
        if not isinstance(raw_parameters, dict):
            raise core.ValidationError("El campo 'parameters' debe ser un objeto")
        arguments = dict(raw_arguments)
        parameters = dict(raw_parameters)
        constructor_names = {
            parameter["name"]
            for parameter in model.get("parameters") or []
            if not parameter.get("variadic")
        }
        method_names = {
            parameter["name"]
            for parameter in method.get("parameters") or []
            if not parameter.get("variadic")
        }
        accepts_extra = any(
            parameter.get("kind") == "var_keyword" for parameter in method.get("parameters") or []
        )
        for name in list(arguments):
            if name in constructor_names and name not in method_names:
                parameters.setdefault(name, arguments.pop(name))
        extras: Dict[str, Any] = {}
        if accepts_extra:
            extras = {name: value for name, value in arguments.items() if name not in method_names}
            for name in extras:
                arguments.pop(name)
        coerced = core.coerce_arguments(core.method_fields(method), arguments)
        return (
            method,
            {**coerced, **extras},
            core.resolved_parameters(model, parameters),
        )

    def _run(self, job_id: str) -> None:
        """Worker body: mark running, execute, persist the outcome."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "pending":
                return
            job["status"] = "running"
            job["started_at"] = iso()
            job["updated_at"] = iso()
            job["attempts"] += 1
            self._persist_locked()
        started = time.monotonic()
        try:
            with self._lock:
                job = self._jobs[job_id]
            if job["kind"] == "fit":
                outcome = self._run_fit(job)
            else:
                outcome = self._run_evaluate(job)
            with self._lock:
                job = self._jobs[job_id]
                job["status"] = "succeeded"
                job["finished_at"] = iso()
                job["elapsed"] = round(time.monotonic() - started, 3)
                job["compute_seconds"] = outcome.get("compute_seconds")
                job["result_type"] = outcome.get("result_type")
                job["result_repr"] = outcome.get("result_repr")
                result_value = outcome.get("result")
                if isinstance(result_value, dict):
                    kept: Dict[str, Any] = {}
                    if isinstance(result_value.get("history"), dict):
                        kept["history"] = result_value["history"]
                    for key in ("folds", "cross_validation"):
                        if key in result_value:
                            kept[key] = result_value[key]
                    if kept:
                        job["result"] = kept
                job["instance"] = {
                    "type": outcome.get("type"),
                    "module": outcome.get("module"),
                    "repr": outcome.get("repr"),
                }
                job["updated_at"] = iso()
                job["log"].append(
                    {
                        "at": iso(),
                        "level": "info",
                        "message": f"Completado en {job['elapsed']} s (cómputo {job.get('compute_seconds')} s)",
                    }
                )
                if outcome.get("save_error"):
                    job["last_error"] = outcome["save_error"]
                    job["log"].append(
                        {"at": iso(), "level": "warning", "message": outcome["save_error"]}
                    )
                if outcome.get("save_warning"):
                    job["log"].append(
                        {"at": iso(), "level": "warning", "message": outcome["save_warning"]}
                    )
                if outcome.get("save_method"):
                    job["log"].append(
                        {
                            "at": iso(),
                            "level": "info",
                            "message": f"Artefacto guardado con {outcome['save_method']}",
                        }
                    )
                if job["kind"] == "fit":
                    artifact_dir = str((job.get("artifact") or {}).get("path") or "")
                    if artifact_dir:
                        folder = Path(artifact_dir)
                        size, files = artifact_stats(folder)
                        load_path = str(outcome.get("load_path") or "")
                        if not load_path and files:
                            load_path = artifact_dir
                        try:
                            folder.mkdir(parents=True, exist_ok=True)
                            loader_name = ""
                            try:
                                model_entry = self._find_model(job["model_id"])
                                loader_name = core.resolve_loader(model_entry).get("name") or ""
                            except core.APIError:
                                pass
                            metadata = {
                                "artifact_id": job["artifact"].get("artifact_id"),
                                "job_id": job["job_id"],
                                "model_id": job["model_id"],
                                "model_name": job.get("model_name") or "",
                                "method": job["method"],
                                "parameters": artifact_parameters(job.get("parameters") or {}),
                                "normalization": job.get("normalization") or "none",
                                "target_normalization": dict(job.get("target_normalization") or {}),
                                "cross_validation": dict(job.get("cross_validation") or {}),
                                "selection": (
                                    (result_value or {}).get("cross_validation")
                                    if isinstance(result_value, dict)
                                    else None
                                ),
                                "created_at": iso(),
                                "load_path": load_path,
                                "loader": loader_name,
                                "files": files,
                                "size_bytes": size,
                            }
                            _atomic_write(
                                folder / "artifact.json",
                                json.dumps(metadata, ensure_ascii=False, indent=2),
                            )
                            size, files = artifact_stats(folder)
                        except OSError as exc:
                            job["log"].append(
                                {
                                    "at": iso(),
                                    "level": "warning",
                                    "message": f"No se pudo escribir artifact.json: {exc}",
                                }
                            )
                        job["artifact"]["size_bytes"] = size
                        job["artifact"]["files"] = files
                        job["artifact"]["load_path"] = load_path or artifact_dir
                        job["artifact"]["save_method"] = outcome.get("save_method") or ""
                        job["artifact"]["metadata_path"] = str(folder / "artifact.json")
                        job["artifact"]["model_id"] = job["model_id"]
                        job["artifact"]["model_name"] = job.get("model_name") or ""
                        job["artifact"]["method"] = job["method"]
                        job["artifact"]["created_at"] = iso()
                self._persist_locked()
        except core.APIError as exc:
            with self._lock:
                job = self._jobs.get(job_id) or {}
                job["status"] = "failed"
                job["finished_at"] = iso()
                job["elapsed"] = round(time.monotonic() - started, 3)
                job["error"] = str(exc)
                detail = str(getattr(exc, "detail", "") or "")
                if detail:
                    job["error_detail"] = detail[-8000:]
                job["updated_at"] = iso()
                job["log"].append({"at": iso(), "level": "error", "message": str(exc)})
                if detail:
                    # Full tracebacks are available in ``error_detail`` (shown
                    # in the error card); keeping them out of the timeline
                    # avoids mixing Keras progress with real log events.
                    job["log"].append(
                        {
                            "at": iso(),
                            "level": "error",
                            "message": "Detalle técnico disponible en la tarjeta de error",
                        }
                    )
                self._persist_locked()
        except BaseException as exc:  # pragma: no cover - unexpected sandbox failure
            with self._lock:
                job = self._jobs.get(job_id) or {}
                job["status"] = "failed"
                job["finished_at"] = iso()
                job["elapsed"] = round(time.monotonic() - started, 3)
                job["error"] = f"{type(exc).__name__}: {exc}"
                job["updated_at"] = iso()
                job["log"].append({"at": iso(), "level": "error", "message": job["error"]})
                self._persist_locked()

    def _run_fit(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Run the fitting call through the sandbox and save the instance."""
        model = self._find_model(job["model_id"])
        method = self._training_method(model, job["method"])
        if method is None:
            raise core.ModelNotFound(
                f'El modelo "{model["id"]}" ya no declara el método "{job["method"]}"'
            )
        save_path = str((job.get("artifact") or {}).get("path") or "")
        if not save_path:
            raise core.ValidationError("El trabajo no tiene una ruta de artefacto")
        parameters = dict(job["parameters"])
        arguments = dict(job["arguments"])
        control = dict(job.get("control") or {})
        if control.get("max_epochs"):
            arguments["epochs"] = int(control["max_epochs"])
        normalization = str(job.get("normalization") or "none")
        if job.get("dataset"):
            data_args, data_params, _ = self._dataset_values(model, job["dataset"], job["method"])
            arguments.update(data_args)
            parameters.update(data_params)
            if normalization != "none":
                arguments, parameters = apply_normalization(arguments, parameters, normalization)
            target_method = str((job.get("target_normalization") or {}).get("method") or "none")
            if target_method != "none":
                _, target_name = xy_argument_names(method)
                arguments, target_stats = apply_target_normalization(
                    arguments, target_method, target_name
                )
                if target_stats:
                    job["target_normalization"] = {"method": target_method, **target_stats}
        series = (job.get("dataset") or {}).get("series") or []
        if training_series_mode(model) == "sequence" and len(series) > 1:
            return self._run_series_fit(job, model, method, parameters, arguments, save_path)
        save_method, save_parameter = save_method_for(model)
        cv_options = dict(job.get("cross_validation") or {})
        if cv_options:
            return self._run_cross_validation(
                job,
                model,
                method,
                parameters,
                arguments,
                save_path,
                save_method,
                save_parameter,
                cv_options,
            )
        result = core.run_invoke(
            model,
            method,
            parameters,
            arguments,
            timeout=float(job["timeout_seconds"]),
            save_path=save_path,
            save_options={
                "method": save_method,
                "path_parameter": save_parameter,
                "layout": save_layout_for(model),
                "filename": save_filename_for(model),
                "pickle_name": "model.pkl",
            },
            compile_options=dict(job.get("compile") or {}) or None,
            training_controls=dict(job.get("control") or {}) or None,
            limits={"cpu": TRAIN_CPU_SECONDS},
        )
        if result.get("module"):
            job["log"].append(
                {"at": iso(), "level": "info", "message": f"Instancia: {result['module']}"}
            )
        return result

    def _run_series_fit(
        self,
        job: Dict[str, Any],
        model: Dict[str, Any],
        method: Dict[str, Any],
        parameters: Dict[str, Any],
        arguments: Dict[str, Any],
        save_path: str,
    ) -> Dict[str, Any]:
        """Train one model per series (Arima is univariate) into the artifact."""
        matrix = parameters.get("datapoints")
        if not isinstance(matrix, list) or not matrix:
            raise core.ValidationError("La matriz de series está vacía")
        fit_names = {parameter["name"] for parameter in method.get("parameters") or []}
        fit_arguments = {key: value for key, value in arguments.items() if key in fit_names}
        outcome = core.run_series_fit(
            model,
            {
                **{key: value for key, value in parameters.items() if key != "datapoints"},
                "datapoints": matrix,
            },
            fit_arguments,
            save_path,
            fit_method=method["name"],
            series_mode="sequence",
            seed=42,
            timeout=float(job["timeout_seconds"]),
            limits={"cpu": TRAIN_CPU_SECONDS},
        )
        files = [str(path) for path in outcome.get("files") or []]
        job["log"].append(
            {
                "at": iso(),
                "level": "info",
                "message": f"{len(files)} modelos entrenados (uno por serie)",
            }
        )
        return {
            "type": model["name"],
            "module": model["module"],
            "repr": f"<{model['name']} · {len(files)} modelos>",
            "compute_seconds": outcome.get("compute_seconds"),
            "result": {"series": len(files), "models": len(files)},
            "result_type": "list",
            "result_repr": f"{len(files)} modelos (uno por serie)",
            "save_path": save_path,
            "load_path": "",
            "save_method": "pickle-batch",
        }

    def _run_cross_validation(
        self,
        job: Dict[str, Any],
        model: Dict[str, Any],
        method: Dict[str, Any],
        parameters: Dict[str, Any],
        arguments: Dict[str, Any],
        save_path: str,
        save_method: str,
        save_parameter: str,
        options: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Fit one model per fold and promote the artifact of the best one.

        Every fold runs in its own sandbox child with a ``validation_data``
        pair, so the returned history carries the ``val_*`` metrics used to rank
        the folds.  The fold folders live under ``save_path/folds`` and are
        removed once the winner is copied to the job artifact root.
        """
        x_name, y_name = xy_argument_names(method)
        x_values = arguments.get(x_name)
        y_values = arguments.get(y_name)
        if (
            not isinstance(x_values, list)
            or not isinstance(y_values, list)
            or not x_values
            or len(x_values) != len(y_values)
        ):
            raise core.ValidationError(
                "La validación cruzada requiere argumentos '%s' e '%s' del mismo tamaño"
                % (x_name, y_name)
            )
        splits = cross_validation.make_folds(
            len(y_values), options["folds"], options["shuffle"], options["seed"]
        )
        base_arguments = dict(arguments)
        base_arguments.pop("validation_split", None)
        fold_root = Path(save_path) / "folds"
        save_options = {
            "method": save_method,
            "path_parameter": save_parameter,
            "layout": save_layout_for(model),
            "filename": save_filename_for(model),
            "pickle_name": "model.pkl",
        }
        fold_results: List[Dict[str, Any]] = []
        total_compute = 0.0
        for index, (train_indices, validation_indices) in enumerate(splits, start=1):
            fold_arguments = dict(base_arguments)
            fold_arguments[x_name] = cross_validation.select_rows(x_values, train_indices)
            fold_arguments[y_name] = cross_validation.select_rows(y_values, train_indices)
            fold_arguments["validation_data"] = [
                cross_validation.select_rows(x_values, validation_indices),
                cross_validation.select_rows(y_values, validation_indices),
            ]
            fold_dir = fold_root / ("fold-%d" % index)
            result = core.run_invoke(
                model,
                method,
                parameters,
                fold_arguments,
                timeout=float(job["timeout_seconds"]),
                save_path=str(fold_dir),
                save_options=save_options,
                compile_options=dict(job.get("compile") or {}) or None,
                training_controls=dict(job.get("control") or {}) or None,
                limits={"cpu": TRAIN_CPU_SECONDS},
            )
            fold_compute = float(result.get("compute_seconds") or 0.0)
            total_compute += fold_compute
            history = (result.get("result") or {}).get("history")
            history = history if isinstance(history, dict) else {}
            metrics: Dict[str, float] = {}
            for key, values in history.items():
                if not isinstance(values, list) or not values:
                    continue
                last = values[-1]
                if isinstance(last, bool):
                    continue
                try:
                    number = float(last)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(number):
                    metrics[key] = number
            fold_results.append(
                {
                    "fold": index,
                    "train_rows": len(train_indices),
                    "validation_rows": len(validation_indices),
                    "score": None,
                    "compute_seconds": round(fold_compute, 3),
                    "metrics": metrics,
                    "history": history,
                    "result": result,
                    "dir": fold_dir,
                }
            )

        requested_metric = str(options.get("metric") or "val_loss")
        metric = requested_metric
        mode = str(options.get("mode") or "min")
        components: List[Dict[str, Any]] = []
        if metric == "balanced":
            scores, components = cross_validation.composite_scores(
                [record["metrics"] for record in fold_results],
                options.get("weights") or {},
            )
            if components:
                for record, score in zip(fold_results, scores):
                    record["score"] = score
                mode = "max"
            else:
                job["log"].append(
                    {
                        "at": iso(),
                        "level": "warning",
                        "message": (
                            "No hay métricas comunes para la selección balanceada; "
                            "se usa val_loss"
                        ),
                    }
                )
                metric = "val_loss"
                mode = "min"
        if metric != "balanced":
            feedback = False
            for record in fold_results:
                score = cross_validation.fold_score(record["history"], metric)
                if score is None and metric != "val_loss":
                    score = cross_validation.fold_score(record["history"], "val_loss")
                    if score is not None:
                        feedback = True
                if score is None:
                    score = cross_validation.fold_score(record["history"], "loss")
                record["score"] = score
            if feedback:
                job["log"].append(
                    {
                        "at": iso(),
                        "level": "warning",
                        "message": (
                            "La métrica %s no aparece en el historial; se usa val_loss"
                            % requested_metric
                        ),
                    }
                )
        if metric == "balanced":
            used = {component["metric"] for component in components}
            skipped = sorted(set((options.get("weights") or {}).keys()) - used)
            if skipped:
                job["log"].append(
                    {
                        "at": iso(),
                        "level": "warning",
                        "message": (
                            "Métricas sin valores en todos los folds: %s" % ", ".join(skipped)
                        ),
                    }
                )
        for record in fold_results:
            job["log"].append(
                {
                    "at": iso(),
                    "level": "info",
                    "message": "Fold %d/%d: %s=%s"
                    % (
                        record["fold"],
                        len(splits),
                        metric,
                        "—" if record["score"] is None else round(record["score"], 6),
                    ),
                }
            )
        best_record = fold_results[0]
        for record in fold_results[1:]:
            score = record["score"]
            if score is not None and (
                best_record["score"] is None
                or cross_validation.is_better(score, best_record["score"], mode)
            ):
                best_record = record
        records = [
            {
                "fold": record["fold"],
                "train_rows": record["train_rows"],
                "validation_rows": record["validation_rows"],
                "score": record["score"],
                "compute_seconds": record["compute_seconds"],
                "metrics": record["metrics"],
            }
            for record in fold_results
        ]
        best = {
            "fold": best_record["fold"],
            "score": best_record["score"],
            "dir": best_record["dir"],
            "result": best_record["result"],
            "history": best_record["history"],
        }
        self._promote_artifact(Path(best["dir"]), Path(save_path))
        shutil.rmtree(fold_root, ignore_errors=True)
        summary = cross_validation.summarise([record["score"] for record in records])
        best_result = dict(best["result"])
        best_result["save_path"] = save_path
        best_result["load_path"] = save_path
        best_result["compute_seconds"] = round(total_compute, 3)
        best_result["result"] = {
            "history": best["history"],
            "folds": records,
            "cross_validation": {
                "folds": len(records),
                "metric": metric,
                "requested_metric": requested_metric,
                "mode": mode,
                "weights": dict(options.get("weights") or {}),
                "components": components,
                "shuffle": options["shuffle"],
                "seed": options["seed"],
                "mean": summary["mean"],
                "std": summary["std"],
                "scores": [record["score"] for record in records],
                "best_fold": best["fold"],
                "best_score": best["score"],
                "train_rows": records[0]["train_rows"],
                "validation_rows": records[0]["validation_rows"],
            },
        }
        return best_result

    @staticmethod
    def _promote_artifact(source: Path, target: Path) -> None:
        """Copy the winning fold's files into the job artifact folder."""
        target.mkdir(parents=True, exist_ok=True)
        if not source.exists():
            return
        for entry in source.iterdir():
            destination = target / entry.name
            if entry.is_dir():
                shutil.copytree(entry, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(entry, destination)

    def _run_evaluate(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Load an artifact (when given) and run a scoring method on the model."""
        model = self._find_model(job["model_id"])
        artifact = job["artifact"] or {}
        if str(artifact.get("save_method") or "") == "pickle-batch":
            raise core.ValidationError(
                "El artefacto contiene varios modelos (uno por serie); "
                "usa «Analizar series» para ver validación y predicción."
            )
        path = str(artifact.get("load_path") or artifact.get("path") or "")
        load = None
        if path:
            loader = core.resolve_loader(model)
            load = {
                "name": loader["name"],
                "path": path,
                "path_parameter": loader.get("path_parameter") or "path",
                "requires_instance": bool(loader.get("requires_instance")),
                "module": loader.get("module") or model["module"],
            }
        method = core.find_method(model, job["method"])
        if method is None:
            raise core.ModelNotFound(
                f'El modelo "{model["id"]}" ya no declara el método "{job["method"]}"'
            )
        result = core.run_invoke(
            model,
            method,
            dict(job["parameters"]),
            dict(job["arguments"]),
            timeout=float(job["timeout_seconds"]),
            load=load,
            limits={"cpu": TRAIN_CPU_SECONDS},
        )
        return result

    # -- queries ---------------------------------------------------------------

    def job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Return the job ``job_id`` or ``None``."""
        with self._lock:
            job = self._jobs.get(str(job_id or "").strip())
            return dict(job) if job else None

    def list(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        """All jobs, newest first (optionally filtered by ``kind``)."""
        wanted = str(kind or "").strip().lower()
        with self._lock:
            jobs = [dict(job) for job in self._jobs.values()]
        if wanted:
            jobs = [job for job in jobs if job["kind"] == wanted]
        jobs.sort(key=lambda job: job.get("created_at") or "", reverse=True)
        return jobs

    def cancel(self, job_id: str) -> bool:
        """Cancel a pending job.  Running jobs cannot be interrupted (the child
        process of ``run_invoke`` has no handle) and finished jobs are untouched."""
        with self._lock:
            job = self._jobs.get(str(job_id or "").strip())
            if not job:
                return False
            if job["status"] != "pending":
                return False
            job["status"] = "cancelled"
            job["error"] = "El trabajo fue cancelado antes de empezar"
            job["finished_at"] = iso()
            job["elapsed"] = 0.0
            job["updated_at"] = iso()
            job["log"].append({"at": iso(), "level": "info", "message": "Trabajo cancelado"})
            self._persist_locked()
        return True

    def delete(self, job_id: str) -> Dict[str, Any]:
        """Remove a job from the registry.  A fit job also removes its artifact
        file; the artifact reference of an evaluate job is kept in the history."""
        with self._lock:
            job = self._jobs.get(str(job_id or "").strip())
            if not job:
                raise core.ModelNotFound(f'Trabajo no encontrado: "{job_id}"')
            deleted_artifact = False
            if job["kind"] == "fit" and isinstance(job.get("artifact"), dict):
                path_value = str(job["artifact"].get("path") or "")
                if path_value:
                    target = None
                    try:
                        target = Path(path_value).expanduser().resolve()
                    except (OSError, ValueError):
                        target = None
                    serving_refs = _serving_referenced_paths()
                    in_use = bool(
                        target
                        and any(
                            ref == target
                            or ref.is_relative_to(target)
                            or target.is_relative_to(ref)
                            for ref in serving_refs
                        )
                    )
                    if in_use:
                        job["log"].append(
                            {
                                "at": iso(),
                                "level": "warning",
                                "message": (
                                    "El artefacto se conserva porque un endpoint de Serving "
                                    "lo está usando"
                                ),
                            }
                        )
                    else:
                        deleted_artifact = remove_artifact(Path(path_value))
                    for key in ("size_bytes", "files", "load_path", "save_method", "metadata_path"):
                        job["artifact"].pop(key, None)
                    if not deleted_artifact and not in_use:
                        job["log"].append(
                            {
                                "at": iso(),
                                "level": "warning",
                                "message": "No se pudo borrar el artefacto",
                            }
                        )
            del self._jobs[job["job_id"]]
            # Analysis results and forecasts are keyed by job; drop them when
            # the job (and its dataset reference) disappears.
            self._series_results.clear()
            self._series_result_order.clear()
            self._series_forecasts.clear()
            self._series_forecast_order.clear()
            removed_orphans = self._purge_orphan_artifacts_locked()
            self._persist_locked()
        return {
            "id": job["job_id"],
            "deleted": True,
            "artifact_deleted": deleted_artifact,
            "orphan_artifacts_deleted": removed_orphans,
        }

    # -- artifacts -------------------------------------------------------------

    def artifact(self, artifact_id: str) -> Optional[Dict[str, Any]]:
        """Return the artifact ``artifact_id`` (from a succeeded fit job)."""
        with self._lock:
            wanted = str(artifact_id or "").strip()
            for job in self._jobs.values():
                artifact = job.get("artifact")
                if not isinstance(artifact, dict):
                    continue
                if str(artifact.get("artifact_id") or "") == wanted:
                    return dict(artifact)
        return None

    def list_artifacts(self) -> List[Dict[str, Any]]:
        """All artifacts of succeeded fit jobs, newest first."""
        found = []
        with self._lock:
            for job in self._jobs.values():
                if job["status"] != "succeeded":
                    continue
                artifact = job.get("artifact")
                if not isinstance(artifact, dict) or not artifact.get("artifact_id"):
                    continue
                record = dict(artifact)
                record["job_id"] = job["job_id"]
                record["status"] = (
                    "ok" if Path(str(record.get("path") or "")).exists() else "missing"
                )
                found.append(record)
        found.sort(key=lambda item: item.get("created_at") or "", reverse=True)
        return found

    def delete_artifact(self, artifact_id: str) -> Dict[str, Any]:
        """Remove the artifact file and clear its reference in the fit job."""
        record = self.artifact(artifact_id)
        if not record:
            raise core.ModelNotFound(f'Artefacto no encontrado: "{artifact_id}"')
        deleted = False
        with self._lock:
            wanted = str(artifact_id or "").strip()
            for job in self._jobs.values():
                artifact = job.get("artifact")
                if (
                    not isinstance(artifact, dict)
                    or str(artifact.get("artifact_id") or "") != wanted
                ):
                    continue
                deleted = remove_artifact(Path(str(artifact.get("path") or "")))
                for key in ("size_bytes", "files", "load_path", "save_method", "metadata_path"):
                    artifact.pop(key, None)
                if not deleted:
                    job["log"].append(
                        {
                            "at": iso(),
                            "level": "warning",
                            "message": "No se pudo borrar el artefacto",
                        }
                    )
                break
        return {"id": wanted, "deleted": deleted}

    @staticmethod
    def _series_cache_store(
        cache: Dict[str, Dict[str, Any]], order: List[str], key: str, value: Dict[str, Any]
    ) -> None:
        """Insert one entry in a bounded in-memory cache (caller holds the lock)."""
        cache[key] = value
        if key in order:
            order.remove(key)
        order.append(key)
        while len(order) > MAX_SERIES_CACHE:
            cache.pop(order.pop(0), None)

    @staticmethod
    def _series_cache_key(
        job: Dict[str, Any],
        series_names: List[str],
        series_mode: str,
        total: int,
        scaling: str,
        validation_mode: str,
        split: int,
        steps: int,
        seed: int,
        fit_arguments: Dict[str, Any],
        predict_arguments: Dict[str, Any],
        *,
        include_split: bool,
    ) -> str:
        """Stable key for the result cache / split-independent forecast cache."""
        dataset = job.get("dataset") or {}
        payload = {
            "job_id": job.get("job_id"),
            "dataset_id": dataset.get("dataset_id"),
            "sample_rows": dataset.get("sample_rows"),
            "series": list(series_names),
            "series_mode": series_mode,
            "total": total,
            "model_id": job.get("model_id"),
            "parameters": job.get("parameters") or {},
            "fit_arguments": fit_arguments,
            "predict_arguments": predict_arguments,
            "scaling": scaling,
            "validation_mode": validation_mode,
            "steps": steps,
            "seed": seed,
            "split": split if include_split else None,
        }
        raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    # -- helpers ---------------------------------------------------------------

    def analyse_series(self, job_id: str, options: Dict[str, Any]) -> Dict[str, Any]:
        """Hold-out validation and future forecast for a ``datapoints`` job.

        The model runs inside a throw-away sandbox child: in ``holdout`` mode it
        is fitted on the first ``1 - validation_ratio`` points to predict the
        held-out tail and fitted again on the whole series to forecast
        ``n_steps`` values.  In ``full`` mode one full-history fit supplies both
        charts.  This method is read-only with respect to the fit artifact: no
        model is saved or rewritten by ``Analizar series``, and results are
        cached by request/forecast signature.
        """
        job = self.job(job_id)
        if job is None:
            raise core.ModelNotFound(f'Trabajo no encontrado: "{job_id}"')
        if job.get("kind") != "fit" or job.get("status") != "succeeded":
            raise core.ValidationError("El análisis de series requiere un job de fit completado")
        dataset = job.get("dataset") or {}
        series_mode = str(dataset.get("series_mode") or "").strip()
        if series_mode not in ("matrix", "sequence"):
            # Jobs created before ``series_mode`` was persisted still know
            # their pipeline from the model catalogue.
            try:
                series_mode = training_series_mode(self._find_model(job["model_id"]))
            except core.APIError:
                series_mode = ""
        if dataset.get("mode") != "datapoints" or series_mode not in ("matrix", "sequence"):
            raise core.ValidationError("El job no usa un dataset de series temporales")
        series_names = dataset.get("series")
        if isinstance(series_names, str):
            series_names = [series_names]
        elif not isinstance(series_names, list):
            series_names = []
        series_names = [str(name).strip() for name in series_names if str(name).strip()]
        if not series_names and dataset.get("target"):
            series_names = [str(dataset["target"]).strip()]
        if not series_names:
            raise core.ValidationError("El job no tiene series temporales seleccionadas")
        record = self.datasets.get(dataset.get("dataset_id"))
        if record is None:
            raise core.ModelNotFound(
                "El dataset del job ya no está en memoria; vuelve a lanzar el job"
            )
        built = training_datasets.build_series(
            record["frame"],
            series_names,
            dataset.get("sample_rows"),
        )
        total = int(built["rows"])
        if total < 8:
            raise core.ValidationError(
                "La serie necesita al menos 8 puntos para validar y predecir"
            )

        def number(
            name: str,
            default: Any,
            minimum: Optional[float] = None,
            maximum: Optional[float] = None,
            cast: type = float,
        ) -> Any:
            value = options.get(name, default)
            if isinstance(value, bool):
                raise core.ValidationError(f"El campo '{name}' debe ser numérico")
            try:
                value = cast(value)
            except (TypeError, ValueError) as exc:
                raise core.ValidationError(f"El campo '{name}' debe ser numérico") from exc
            if minimum is not None and value < minimum:
                raise core.ValidationError(f"El campo '{name}' debe ser >= {minimum:g}")
            if maximum is not None and value > maximum:
                raise core.ValidationError(f"El campo '{name}' debe ser <= {maximum:g}")
            return value

        ratio = number("validation_ratio", 0.2, 0.05, 0.9)
        steps = number("n_steps", 12, 1, 365, int)
        sigma = number("sigma", 0.0, 0.0, 1.0)
        mov = number("mov", 200, 2, None, int)
        walkers = number("n_walkers", 1, 1, mov, int)
        seed = number("seed", 42, 0, None, int)
        scaling = options.get("scaling")
        if scaling in (None, ""):
            raw_scale = options.get("scale", True)
            if isinstance(raw_scale, str):
                raw_scale = raw_scale.strip().lower() not in ("0", "false", "no", "off")
            scaling = "detrend_minmax" if raw_scale else "none"
        scaling = training_datasets.scaling_method(scaling)
        validation_mode = str(options.get("validation_mode") or "holdout").strip().lower()
        validation_mode = {
            "in_sample": "full",
            "insample": "full",
            "same": "full",
            "all": "full",
            "out_of_sample": "holdout",
            "oos": "holdout",
            "validation": "holdout",
        }.get(validation_mode, validation_mode)
        if validation_mode not in ("holdout", "full"):
            raise core.ValidationError("El modo de validación debe ser 'holdout' o 'full'")
        split = max(3, min(total - 1, int(round(total * (1.0 - ratio)))))

        actual = built["datapoints"]
        scaled_full = actual
        series_stats: List[Dict[str, Any]] = []
        if scaling != "none":
            # One DataScaler-compatible transform over the **whole** series, as
            # in examples/Regression_Models.ipynb (``scaler = DataScaler(a)``).
            # The validation model trains on the first ``split`` points of this
            # scaled series, so both charts share the notebook's scale.
            scaled_full, series_stats = training_datasets.fit_series_scaler(actual, scaling)
        validation_input = [row[:split] for row in scaled_full]
        forecast_input = scaled_full

        model = self._find_model(job["model_id"])
        fit_method = training_fit_method(model)
        if fit_method is None:
            raise core.ValidationError("El modelo no declara un método de entrenamiento")
        fit_names = {parameter["name"] for parameter in fit_method.get("parameters") or []}
        fit_arguments: Dict[str, Any] = {}
        if "sigma" in fit_names:
            fit_arguments["sigma"] = sigma
        if "mov" in fit_names:
            fit_arguments["mov"] = mov
        if "mode" in fit_names:
            fit_arguments["mode"] = False
        if "nwalkers" in fit_names:
            fit_arguments["nwalkers"] = walkers
        if "weights" in fit_names:
            fit_arguments["weights"] = False
        predict_method = core.find_method(model, "predict")
        if predict_method is None:
            raise core.ValidationError("El modelo no declara un método predict")
        predict_names = {parameter["name"] for parameter in predict_method.get("parameters") or []}
        predict_arguments: Dict[str, Any] = {}
        if "n_walkers" in predict_names:
            predict_arguments["n_walkers"] = walkers
        if "name" in predict_names:
            predict_arguments["name"] = "series_analysis"
        if "save" in predict_names:
            predict_arguments["save"] = False
        constructor_parameters = {
            key: value
            for key, value in (job.get("parameters") or {}).items()
            if key != "datapoints"
        }
        result_key = self._series_cache_key(
            job,
            built["series"],
            series_mode,
            total,
            scaling,
            validation_mode,
            split,
            steps,
            seed,
            fit_arguments,
            predict_arguments,
            include_split=True,
        )
        forecast_key = self._series_cache_key(
            job,
            built["series"],
            series_mode,
            total,
            scaling,
            validation_mode,
            split,
            steps,
            seed,
            fit_arguments,
            predict_arguments,
            include_split=False,
        )
        with self._lock:
            cached_result = self._series_results.get(result_key)
            cached_forecast = self._series_forecasts.get(forecast_key)
        if cached_result is not None:
            return {**cached_result, "cached": True}

        def run_child(*, validation_only: bool = False) -> Dict[str, Any]:
            return core.run_series_analysis(
                model,
                {**constructor_parameters, "datapoints": forecast_input},
                fit_arguments,
                predict_arguments,
                split,
                steps,
                validation_datapoints=validation_input,
                fit_method=fit_method["name"],
                predict_method=predict_method["name"],
                series_mode=series_mode,
                validation_mode=validation_mode,
                validation_only=validation_only,
                seed=seed,
                timeout=SERIES_ANALYSIS_TIMEOUT,
                limits={"cpu": TRAIN_CPU_SECONDS},
            )

        full_cache_hit = False
        cached_forecast_used = False
        result: Optional[Dict[str, Any]] = None
        if validation_mode == "full" and cached_forecast is not None:
            # One full-history fit already contains the in-sample tail; changing
            # the validation slider only changes how that fit is sliced.
            result = {
                "validation_full": cached_forecast["validation_full"],
                "forecast_full": cached_forecast["forecast_full"],
                "forecast": cached_forecast["forecast"],
                "split": split,
                "holdout": total - split,
                "validation_mode": "full",
                "validation_training_rows": total,
                "forecast_training_rows": total,
                "compute_seconds": cached_forecast.get("compute_seconds"),
            }
            full_cache_hit = True
            cached_forecast_used = True
        elif validation_mode == "holdout" and cached_forecast is not None:
            # The full-history forecast does not depend on the split.  Retrain
            # only the hold-out model, then merge the cached forecast.
            result = run_child(validation_only=True)
            result["forecast_full"] = cached_forecast["forecast_full"]
            result["forecast"] = cached_forecast["forecast"]
            result["forecast_training_rows"] = total
            result["validation_mode"] = "holdout"
            cached_forecast_used = True
        if result is None:
            result = run_child()
            # Cache the raw (scaled) forecast; scaling is inverted below.
            if validation_mode == "full":
                forecast_payload = {
                    "validation_full": result.get("validation_full"),
                    "forecast_full": result.get("forecast_full"),
                    "forecast": result.get("forecast"),
                    "compute_seconds": result.get("compute_seconds"),
                }
            else:
                forecast_payload = {
                    "forecast_full": result.get("forecast_full"),
                    "forecast": result.get("forecast"),
                    "compute_seconds": result.get("compute_seconds"),
                }
            if forecast_payload.get("forecast_full") and forecast_payload.get("forecast"):
                with self._lock:
                    self._series_cache_store(
                        self._series_forecasts,
                        self._series_forecast_order,
                        forecast_key,
                        forecast_payload,
                    )
        validation_full = result.get("validation_full") or []
        if not validation_full:
            fallback = result.get("validation") or []
            validation_full = [
                [0.0] * split + list(fallback[index] if index < len(fallback) else [])
                for index in range(len(actual))
            ]
        forecast_full = result.get("forecast_full") or []
        if forecast_full:
            if scaling != "none":
                forecast_full = training_datasets.apply_series_scaler(
                    forecast_full, series_stats, 0
                )
            forecast_fitted = [row[:total] for row in forecast_full]
            forecast_values = [row[total:] for row in forecast_full]
        else:
            forecast_fitted = []
            forecast_values = result.get("forecast") or []
            if scaling != "none":
                forecast_values = training_datasets.apply_series_scaler(
                    forecast_values, series_stats, total
                )
        if scaling != "none" and validation_full:
            validation_full = training_datasets.apply_series_scaler(
                validation_full, series_stats, 0
            )
        fitted = [row[:split] for row in validation_full]
        validation = [row[split:] for row in validation_full]
        metrics = []
        for index, name in enumerate(built["series"]):
            predicted = validation[index] if index < len(validation) else []
            metrics.append({"series": name, **_series_metrics(actual[index][split:], predicted)})
        label_column = str(dataset.get("label_column") or "") or (
            training_datasets.series_label_column(record["frame"], built["series"])
        )
        response = {
            "job_id": job["job_id"],
            "series": built["series"],
            "rows": total,
            "split": int(result.get("split") or split),
            "holdout": int(result.get("holdout") or (total - split)),
            "validation_ratio": ratio,
            "n_steps": steps,
            "sigma": sigma,
            "mov": mov,
            "n_walkers": walkers,
            "seed": seed,
            "scale": scaling != "none",
            "scaling": scaling,
            "validation_mode": validation_mode,
            "validation_training_rows": int(
                result.get("validation_training_rows")
                or (total if validation_mode == "full" else split)
            ),
            "forecast_training_rows": int(result.get("forecast_training_rows") or total),
            "series_mode": series_mode,
            "labels": training_datasets.series_labels(
                record["frame"], label_column, built["indices"]
            ),
            "future_labels": training_datasets.future_series_labels(
                record["frame"], label_column, built["indices"], steps
            ),
            "actual": actual,
            "fitted": fitted,
            "validation": validation,
            "forecast": forecast_values,
            "forecast_fitted": forecast_fitted,
            "metrics": metrics,
            "compute_seconds": result.get("compute_seconds"),
            "elapsed": result.get("elapsed"),
        }
        with self._lock:
            self._series_cache_store(
                self._series_results, self._series_result_order, result_key, response
            )
        response = dict(response)
        response["cached"] = bool(full_cache_hit)
        response["cached_forecast"] = bool(cached_forecast_used)
        return response

    def overwrite_series(self, job_id: str, options: Dict[str, Any]) -> Dict[str, Any]:
        """Retrain and replace the saved fit artifact with the analysis config.

        This is the only analysis path that writes a model.  It fits the full
        selected series (the same model used by ``Predicción futura``) with the
        analysis fit arguments and scaling, trains into a hidden staging folder,
        and replaces the **existing artifact folder** only after the fit succeeds.
        Serving paths therefore keep pointing at the updated model.  A failed
        overwrite leaves the previous artifact intact.
        """
        job = self.job(job_id)
        if job is None:
            raise core.ModelNotFound(f'Trabajo no encontrado: "{job_id}"')
        if job.get("kind") != "fit" or job.get("status") != "succeeded":
            raise core.ValidationError(
                "Solo se puede sobrescribir el modelo de un job de fit completado"
            )
        dataset = job.get("dataset") or {}
        if dataset.get("mode") != "datapoints":
            raise core.ValidationError("El job no usa un dataset de series temporales")
        if self.datasets.get(dataset.get("dataset_id")) is None:
            raise core.ModelNotFound(
                "El dataset del job ya no está en memoria; vuelve a lanzar el job"
            )
        model = self._find_model(job["model_id"])
        method = self._training_method(model, job["method"])
        if method is None:
            raise core.ValidationError("El job no declara un método de entrenamiento")

        def number(
            name: str,
            default: Any,
            cast: type,
            minimum: Optional[float] = None,
            maximum: Optional[float] = None,
        ) -> Any:
            value = options.get(name, default)
            if isinstance(value, bool):
                raise core.ValidationError(f"El campo '{name}' debe ser numérico")
            try:
                value = cast(value)
            except (TypeError, ValueError) as exc:
                raise core.ValidationError(f"El campo '{name}' debe ser numérico") from exc
            if minimum is not None and value < minimum:
                raise core.ValidationError(f"El campo '{name}' debe ser >= {minimum:g}")
            if maximum is not None and value > maximum:
                raise core.ValidationError(f"El campo '{name}' debe ser <= {maximum:g}")
            return value

        sigma = number("sigma", 0.0, float, 0.0, 1.0)
        mov = number("mov", 200, int, 2)
        walkers = number("n_walkers", 1, int, 1, mov)
        scaling = training_datasets.scaling_method(options.get("scaling"))
        fit_names = {parameter["name"] for parameter in method.get("parameters") or []}
        fit_arguments: Dict[str, Any] = {}
        if "sigma" in fit_names:
            fit_arguments["sigma"] = sigma
        if "mov" in fit_names:
            fit_arguments["mov"] = mov
        if "mode" in fit_names:
            fit_arguments["mode"] = False
        if "nwalkers" in fit_names:
            fit_arguments["nwalkers"] = walkers
        if "weights" in fit_names:
            fit_arguments["weights"] = False

        existing_artifact = dict(job.get("artifact") or {})
        artifact_id = str(
            existing_artifact.get("artifact_id") or new_artifact_id(job.get("model_id") or "")
        )
        artifact_dir = Path(
            str(existing_artifact.get("path") or artifact_path(artifact_id, self.directory))
        )
        artifact_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = artifact_dir.parent / f".{artifact_id}-next-{uuid.uuid4().hex[:8]}"
        staging.mkdir(parents=True, exist_ok=True)
        job_copy = copy.deepcopy(job)
        job_copy["artifact"] = {"artifact_id": artifact_id, "path": str(staging)}
        job_copy["arguments"] = dict(fit_arguments)
        job_copy["normalization"] = scaling
        job_copy["cross_validation"] = {}
        job_copy["log"] = []
        job_copy["status"] = "succeeded"
        job_copy["kind"] = "fit"
        try:
            outcome = self._run_fit(job_copy)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

        def final_artifact_path(value: Any) -> str:
            text = str(value or "").strip()
            if not text:
                return ""
            if text == str(staging):
                return str(artifact_dir)
            prefix = str(staging) + os.sep
            if text.startswith(prefix):
                return str(artifact_dir / text[len(prefix) :])
            return text

        try:
            size, files = artifact_stats(staging)
            if not files:
                raise core.ValidationError("El entrenamiento no generó archivos de artefacto")
            load_path = final_artifact_path(outcome.get("load_path"))
            if not load_path and files:
                load_path = str(artifact_dir)
            loader_name = ""
            try:
                loader_name = core.resolve_loader(model).get("name") or ""
            except core.APIError:
                pass
            metadata = {
                "artifact_id": artifact_id,
                "job_id": job_id,
                "model_id": job["model_id"],
                "model_name": job.get("model_name") or "",
                "method": job["method"],
                "parameters": artifact_parameters(job.get("parameters") or {}),
                "arguments": artifact_parameters(fit_arguments),
                "normalization": scaling,
                "target_normalization": dict(job.get("target_normalization") or {}),
                "cross_validation": {},
                "created_at": iso(),
                "load_path": load_path,
                "loader": loader_name,
                "files": files,
                "size_bytes": size,
                "series_scaling": scaling,
                "series_overwrite": True,
                "overwritten_from": existing_artifact.get("artifact_id"),
            }
            _atomic_write(
                staging / "artifact.json",
                json.dumps(metadata, ensure_ascii=False, indent=2),
            )
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise

        # Replace the existing artifact folder atomically.  Serving/model paths
        # use this folder (or a file inside it), so they keep working after the
        # overwrite and see the new model on the next load/restart.
        backup = artifact_dir.parent / f".{artifact_id}-old-{uuid.uuid4().hex[:8]}"
        try:
            if artifact_dir.exists():
                os.replace(artifact_dir, backup)
            os.replace(staging, artifact_dir)
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
        except BaseException:
            if backup.exists() and not artifact_dir.exists():
                os.replace(backup, artifact_dir)
            shutil.rmtree(staging, ignore_errors=True)
            raise
        size, files = artifact_stats(artifact_dir)

        with self._lock:
            current = self._jobs.get(str(job_id or "").strip())
            if current is None:
                shutil.rmtree(artifact_dir, ignore_errors=True)
                raise core.ModelNotFound(f'Trabajo no encontrado: "{job_id}"')
            current["artifact"] = {
                "artifact_id": artifact_id,
                "path": str(artifact_dir),
                "load_path": load_path,
                "loader": loader_name,
                "files": files,
                "size_bytes": size,
                "metadata_path": str(artifact_dir / "artifact.json"),
                "save_method": outcome.get("save_method") or "",
                "model_id": job["model_id"],
                "model_name": job.get("model_name") or "",
                "method": job["method"],
                "created_at": iso(),
                "series_scaling": scaling,
                "overwritten_from": existing_artifact.get("artifact_id"),
            }
            current["arguments"] = dict(fit_arguments)
            current["normalization"] = scaling
            current["updated_at"] = iso()
            current["log"].append(
                {
                    "at": iso(),
                    "level": "info",
                    "message": (
                        "Modelo sobrescrito con la configuración de Analizar series: "
                        f"escalado {scaling}, argumentos {fit_arguments}"
                    ),
                }
            )
            self._persist_locked()
        return {
            "job_id": job_id,
            "artifact_id": artifact_id,
            "files": files,
            "size_bytes": size,
            "load_path": load_path,
            "save_method": outcome.get("save_method") or "",
            "normalization": scaling,
            "arguments": fit_arguments,
            "message": "Modelo sobrescrito con la configuración analizada",
        }

    def _find_model(self, model_id: str) -> Dict[str, Any]:
        """Resolve ``model_id`` against the catalog (the single source of truth)."""
        model = core.MODELS_BY_ID.get(str(model_id or "").strip())
        if not model:
            raise core.ModelNotFound(f'Modelo no encontrado: "{model_id}"')
        return model
