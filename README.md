![likelihood](https://raw.githubusercontent.com/jzsmoreno/likelihood/main/likelihood.png)

![GitHub last commit](https://img.shields.io/github/last-commit/jzsmoreno/likelihood?style=for-the-badge)
![GitHub repo size](https://img.shields.io/github/repo-size/jzsmoreno/likelihood?style=for-the-badge)
![License](https://img.shields.io/github/license/jzsmoreno/likelihood?style=for-the-badge)

<!-- Project description -->
This repository contains the code to build the [likelihood package](./likelihood/) which contains tools for typical tasks in maintain machine learning models in production and the training of custom models, for more information review our [`documentation`](https://jzsmoreno.github.io/likelihood/).

## Prerequisites

Before you begin, ensure you have met the following requirements:

* You have a _Windows/Linux/Mac_ machine running [Python 3.10+](https://www.python.org/).
* You have installed the latest versions of [`pip`](https://pip.pypa.io/en/stable/installing/) and [`virtualenv`](https://virtualenv.pypa.io/en/stable/installation/) or `conda` ([Anaconda](https://www.anaconda.com/distribution/)).

## Installation

This package can be easily installed with pip:
```bash
pip install likelihood
```

## Examples

You can check the [examples](https://github.com/jzsmoreno/likelihood/tree/main/examples) folder.

More examples will be added soon.

## Repository layout

```text
likelihood/          # installable machine-learning package
server/              # FastAPI catalogue and its domain layers
web/                 # browser assets served by the catalogue
data/
  notebooks/         # generated Jupyter notebooks
  output/            # runtime stores (serving events, training artifacts)
deploy/              # Dockerfile and docker-compose.yml
tests/               # pytest suites
examples/            # example notebooks
docs/                # generated API documentation
```

## Model catalog web server

The repository includes a FastAPI catalogue (`server/server_fastapi.py`) backed by
the shared domain layer in `server/server_core.py`, which introspects the package
sources through `server/model_catalog.py`. Nothing is hardcoded: the model list,
signatures, parameters, methods, examples and notebooks are all derived from the
real implementation.

Install the optional server dependencies and start it:

```bash
pip install "likelihood[server]"                              # fastapi + uvicorn
uvicorn server_fastapi:app --app-dir server --port 8000       # http://127.0.0.1:8000
python3 server/server_fastapi.py --port 8080 -v               # custom port, log every request
python3 server/server_fastapi.py --list                       # print the catalog and exit
python3 server/server_fastapi.py --version                    # package version and exit
```

The browser UI is available at `/`, `/preview/<model_id>`, `/serving` and
`/monitoring` (plus `/serving/<endpoint_id>` and `/monitoring/<endpoint_id>`).
`/docs` is the FastAPI Swagger UI and `/api/openapi.json` the generated OpenAPI
document. Assets live in `web/` and are served with `ETag` and `Cache-Control`
headers.

The interface follows one design system inspired by the Databricks platform:

| File | Purpose |
| --- | --- |
| `web/app.css` | Shared design tokens and components (top bar, sidebar, panels, tables, badges, buttons, forms, drawer, dark theme, responsive rules). |
| `web/index.html` | Catalog workspace: collapsible navigation, KPI tiles, table and card views, filters, an info panel for descriptions and a model details drawer. |
| `web/catalog.js` | Catalog behaviour (search, facets, ordering, URL state, drawer). |
| `web/preview.html`, `web/preview.css` | Model page rendered by the server from the introspection catalog. |
| `web/preview.js` | Playground, method invocation and saved-model loading on the model page. |
| `web/serving.html`, `web/serving.js` | Model Serving workspace: endpoint list, deployment wizard, inference playground and generated API docs. |
| `web/monitoring.html`, `web/monitoring.js` | Model Monitoring dashboard: KPIs, latency, errors, usage and endpoint-level analytics. |
| `web/training.html`, `web/training.js` | Model Training workspace: fit/evaluate jobs, sandboxed execution, artifacts and job history. |
| `web/charts.js` | Dependency-free SVG/HTML chart library (lines, stacked bars, horizontal bars, donuts). |
| `web/platform.css` | Serving/monitoring components layered on the shared design tokens. |

The catalog is re-introspected when a model source changes (`LM_CATALOG_TTL`), so
editing `likelihood/models` is reflected without restarting the server.

### Model Serving and Model Monitoring

Two additional workspaces extend the catalog. They reuse the **same** introspection
catalog, the sandboxed child-process invocation (`server_core.run_invoke`) and the
saved-model loaders (`server_core.prepare_load` / `run_load`): the serving layer does
not duplicate model-loading logic.

| Page | Purpose |
| --- | --- |
| `/serving` | Deploy an invokable method as an HTTP endpoint, list endpoints and manage their lifecycle. |
| `/serving/<endpoint_id>` | Endpoint detail: configuration, deployment log, inference playground, activity and generated API usage. |
| `/monitoring` | Global dashboard over every inference served by the endpoints. |
| `/monitoring/<endpoint_id>` | KPIs, latency, errors, usage patterns and request history of one endpoint. |

The deployment wizard walks through four steps: select a model from the catalog,
optionally load a trained artifact (loader + path, with the in-app file browser),
select an inference method (only JSON-callable methods that do not train/build the
model), and configure the endpoint name, timeout and concurrency. The configuration
is validated before creation; the artifact is then loaded in a background thread and
the endpoint reports `deploying` until it becomes `running` (or `failed` with the real
error and log). Endpoints support stop, restart/start and delete.

Each endpoint exposes `POST /api/serving/endpoints/<id>/predict`, accepts the
`{"input": ...}` shorthand for single-argument methods, `{"inputs": {...}}` or
`{"arguments": {...}}`, and returns the JSON projection of the method result plus a
`request_id` and the measured latency. Every call (successful or failed) appends one
line to `events.jsonl`; that file is the **only** source of the monitoring metrics.
Nothing is fabricated: an empty store renders zero KPIs and explicit empty states.

The API usage tab is generated from the deployed method (`GET
/api/serving/endpoints/<id>/docs`): Python, cURL, JavaScript and raw HTTP samples, the
real parameter schema, the payload example, the expected response and the Bearer
token instructions when `LM_API_TOKEN` protects the API. Samples and copy buttons are
dynamic; there is no hardcoded model or endpoint name. The payload example is shaped
from the deployment's constructor parameters and, for loaded endpoints, from the
artifact metadata or the loaded instance's public scalar attributes, so the Probar
JSON uses the model's real feature count in both modes.

#### Model instances and deployments

Serving separates three identities that version 1 of the store conflated:

| Identity | Example | Meaning |
| --- | --- | --- |
| `model_type_id` | `HMM` | The model class/architecture discovered by the catalog. |
| `model_id` | `mdl-4f7a1c2b9d01` | One registered model instance (constructor/load configuration). |
| `deployment_id` / `id` | `hmm-forward-prod` | One HTTP deployment. |

Model instances are stored in `models.json` and exposed through
`GET/POST /api/serving/models`. Deploying without a `model_id` creates a new unique
instance; sending an existing `model_id` reuses it, so one model can feed several
deployments while every deployment keeps its own `deployment_id`. `model_type_id`
accepts the catalog id, and requests using the old `model_id: "HMM"` form still work:
if no instance with that id exists, it is treated as the catalog type. Existing
version-1 `deployments.json` and `events.jsonl` files are migrated on startup to the
version-2 schema with stable unique ids.

#### Monitoring retention and deletion

Every event carries both the unique `model_id` and the `deployment_id`. The endpoint
detail page and the endpoint monitoring page include a **Borrar métricas** action
(with confirmation) that clears only the events of that deployment. Permanently
deleting a deployment automatically deletes its monitoring metrics. Neither action
deletes the catalog model nor the registered model instance; another deployment of
the same instance keeps its metrics and keeps working. Manual cleanup is also
available through `DELETE /api/serving/endpoints/<deployment_id>/metrics` (and the
alias `DELETE /api/monitoring/endpoints/<deployment_id>/metrics`).

Deployments and events are persisted in `data/output/serving/` (override with
`LM_SERVING_STORE`). `deployments.json` survives a restart; the event log is a bounded
JSONL file that is rotated when it grows beyond 16 MiB. Inference runs in short-lived
child processes, so per-endpoint CPU/GPU sampling is not available: the resources panel
reports the server process (when the optional `psutil` package is installed) and states
the limitation explicitly instead of inventing numbers. Every prediction starts the
same sandboxed child interpreter as `POST /api/models/<id>/invoke`; for TensorFlow or
Torch models the first call of each request includes the import time, so size the
endpoint `timeout_seconds` (and `LM_INVOKE_TIMEOUT`) accordingly.

### Playground defaults and example inputs

The Playground shows each constructor parameter with the value the model really
uses: the default recorded in the source, the catalogue sample when the parameter
is required and has no default, and an empty field when it is optional and has no
default. The **Datos de ejemplo** button (`POST /api/models/<id>/sample`) returns
exactly the same values for the arguments of the selected method, so an example
never replaces a configured default:

- a declared default is sent untouched, `0`, `False`, `""` and `[]` included;
- a default that JSON cannot carry (`np.array([])`, `nn.SELU()`) is ignored, so the
  field keeps an editable sample instead of an unusable string;
- an optional argument without a default is left out, so the method keeps its own
  default instead of receiving an invented value;
- only a required argument without a default is generated, shaped by the
  constructor values (`input_shape_parm`, `state_dim`, `n_features`, `n_states`,
  `n_observations`…).

Arrays and tensors (`np.ndarray`, `torch.Tensor`, `tf.Tensor`, `List[...]`) count as
JSON-friendly: the invoke tab suggests a matrix shaped by the constructor and the
sandbox builds the declared object (a `torch.Tensor` for torch annotations), so
methods such as `MultiBanditNet.forward(state)` can be called from the page.

The page keeps the two constructor forms (Playground and the invoke tab) in sync
and regenerates the examples while you edit them: the suggested inputs always
match the values used by the next request, and loading a saved model or picking
another method rebuilds them with the new defaults.

### Saving and loading models

Models that declare a `load`/`load_model` method are shown as *Cargables* in the
UI: their page offers "Cargar un modelo guardado" and
`POST /api/models/<id>/load` restores the instance from a path.

| Model | Save with | Load with | Artifact |
| --- | --- | --- | --- |
| `HMM`, `Arima`, `FourierRegression` | `save_model()` | `load_model()` | pickle |
| `AutoClassifier`, `EnsembleClassifier` | `save()` | `load()` | directory: JSON metadata + Keras components |
| `SimulationEngine` | `save()` | `load()` | pickle |
| `MultiBanditNet` | `save()` | `load()` | Torch checkpoint (config + `state_dict`) |
| `GANRegressor` | `save_model()` | `load_model()` | Keras artifact (`.keras` archive or SavedModel) |
| `ActionSpace` | `save()` | `load()` | pickle |

The Keras artifacts follow the installed TensorFlow: TF > 2.15 writes a single
`.keras` archive while TF <= 2.15 keeps the `save_format="tf"` SavedModel
directory. `AutoClassifier`, `EnsembleClassifier` and `GANRegressor` switch
automatically and their loaders accept either format.

The path field also has an **Examinar…** button that opens an in-app file
browser (`GET /api/files`). It starts at `LM_LOAD_ROOT` (the repository by
default), never navigates above it, and fills the path with the selected file or
folder, so SavedModel/Keras directories can be picked without typing. Set
`LM_FILE_BROWSER=0` to remove it.

#### The saved model is remembered per page

The model page keeps the artifact you selected (path, loader and the constructor
values used to verify it) in `localStorage` under `lm-model-context:<model_id>`.
On the next visit it restores the field, opens the panel, ticks **Usar el modelo
guardado en las peticiones** and rebuilds the playground, the constructor form
and the example arguments from those values, so the third tab is immediately
usable.

While that checkbox stays ticked, every invocation reuses the artifact: the
session is opened with `{"loader": ..., "path": ...}` instead of constructor
arguments (`POST /api/models/<id>/sessions`), and direct invocations send
`path`/`loader` alongside the method (`POST /api/models/<id>/invoke`). Loaders
that do not need a live instance (`requires_instance` is false) skip the
constructor form; the rest keep sending its values.

**Restablecer modelo** asks for confirmation and then forgets the stored
artifact, closes the open session, clears the results and reloads the catalogue
defaults in the playground and in the two forms. Unticking the checkbox, or
editing the path, keeps the request in constructor mode (and closes the instance
that was built from the old artifact).

`EarlyStopping` is a training callback without a checkpoint of its own, and the
remaining classes are not loadable by design: `Env`, `AutoQL` and `GetInsights`
wrap live objects supplied by the caller, and `OptionCriticEnv` is a simulator
derived from an episode dataset. Their docstrings state the reason.

### Model Training

The `/training` workspace creates fit/evaluate jobs, runs them through the same
sandboxed child interpreter and stores the resulting instance as an artifact.
Each fit job gets its own folder under
`data/output/training/artifacts/<artifact_id>/` with an `artifact.json` and the
files written by the model's native `save`/`save_model` method (or a Keras /
pickle fallback). The metadata also stores the scalar constructor parameters
(for example `input_shape_parm` and `num_classes`) so Serving can infer the
expected input shape without loading the artifact first. The job exposes
`artifact.load_path`, which is the path to use
when creating a Serving deployment; folder layouts such as
`AutoClassifier` components and `EnsembleClassifier` directories are preserved.
The legacy `AutoClassifier.load()` object exposes `predict`; Serving maps the
catalog's `call`/`forward` aliases to it when the loaded class does not define
them.
`GET /api/training/models` lists the catalog models that can be trained. Models
whose required constructor fields cannot be sent as JSON (for example `AutoQL`,
which needs live `env`/`model` objects) are omitted from the selector.

The job wizard can load curated examples: `AutoClassifier` for classification
(`x` 12×4, `y` with 3 classes) and `GANRegressor` for regression (`x` 8×3, `y`
with continuous targets). The examples also fill the Keras `compile` section with
the appropriate loss/metrics.

For Keras fits, the optional `control` field enables a predefined target metric
(`loss`, `val_loss`, `accuracy`, `val_accuracy`, `precision`, `val_precision`,
`recall`, `val_recall`, `f1_score`, `val_f1_score`, `mae`, `val_mae`,
`mse`, `val_mse`, `root_mean_squared_error`, `val_root_mean_squared_error`,
`r2_score`, `val_r2_score`, `mean_absolute_percentage_error`/`mape`, etc.). The
action can stop at a target value (the target callback stops as soon as the
metric reaches it), reduce the learning rate on a plateau (`ReduceLROnPlateau`),
or do both. The wizard exposes it as an opt-in checkbox, with a `max_epochs`
budget (50 by default) so the callback has time to act; a normal Keras fit is
unchanged unless the control is enabled.

Dataset classification labels are factorized to integer codes (`0..n-1`); they
are **not** one-hot encoded. The default Keras compilation therefore uses
`sparse_categorical_crossentropy` for multiclass targets. Direct
`arguments.y` values are passed through as JSON data, so use integer class
labels for the sparse loss or send one-hot targets only with
`categorical_crossentropy` explicitly.

The training form can normalize input features before `fit` with `standard`
(z-score), `minmax` (0..1) or `minmax_symmetric` (-1..1). Normalization applies
to `x`/`X` and `datapoints`.

Regression targets can be normalized too with `target_normalization`
(`auto`, `none`, `standard`, `minmax`, `minmax_symmetric`). `auto` (the default)
reuses the feature method when the resolved task is a regression, so one
selection scales both sides; classification labels are never scaled. The job and
`artifact.json` store the scaler under `target_normalization`, because a saved
regressor predicts in normalized units. Invert with
`y = prediction * std + mean` (`standard`),
`y = prediction * (max - min) + min` (`minmax`) or
`y = (prediction + 1) / 2 * (max - min) + min` (`minmax_symmetric`). A
multi-output regression stores one entry per output under
`target_normalization.columns`.

Datasets can be loaded from an uploaded CSV, XLSX or Parquet file, or from an
HTTP(S) URL (`POST /api/training/datasets/inspect` and
`POST /api/training/datasets/upload`). The wizard previews the first rows and
lets you select the numeric
X columns plus the Y/target column (or a single `datapoints` column for models
such as `Arima` and `FourierRegression`). Text classification labels are encoded
as integers and the class mapping is shown in the job. The parsed dataset stays
on the server; the job stores only a compact reference and the column selection,
so large files (for example the 20k-row housing dataset) do not bloat
`jobs.json`.

Validated dataset examples:

```text
https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv
  AutoClassifier: 150 rows, 4 X columns → species (3 classes)

https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv
  GANRegressor: 20,433 valid rows, 8 X columns → median_house_value
```

Set `LM_TRAINING_DATASET_BYTES`, `LM_TRAINING_DATASET_ROWS`,
`LM_TRAINING_DATASET_COLUMNS` or `LM_TRAINING_DATASETS` to tune the upload size,
row/column limits and the number of datasets kept in memory.

A training child is bounded by the wall-clock `LM_TRAINING_TIMEOUT` (60 s by
default) and, unlike a playground run, is **not** subject to the playground CPU
cap (`LM_PLAYGROUND_CPU`, 30 s by default). `RLIMIT_CPU` counts CPU time across
every TensorFlow thread, so that cap could kill a multi-threaded fit with exit
code `-24` (`SIGXCPU`) long before its wall-clock budget, leaving no artifact.
Set `LM_TRAINING_CPU` to re-enable a CPU cap for training children (`0`, the
default, disables it).

The AST catalog cannot see methods inherited from external frameworks, so
`keras.Model.fit` is not part of `model["methods"]`. The training server adds a
small **Keras adapter** for models whose base class is `Model` (currently
`AutoClassifier` and `GANRegressor`): it exposes a synthetic `fit(x, y, ...)`,
compiles the model with a conservative default (`adam` + `mse` plus
`mae`/`mse`/`root_mean_squared_error`/`r2_score` metrics for regression, or
`sparse_categorical_crossentropy` + `accuracy`/`precision`/`recall`/`f1_score`/`auc`
for a softmax/sigmoid classifier) and then calls the inherited `fit`. A job can
override the defaults:

```json
{
  "model_id": "AutoClassifier",
  "parameters": {
    "input_shape_parm": 4,
    "num_classes": 3,
    "units": 8,
    "activation": "relu"
  },
  "arguments": {"x": [[0.1, 0.2, 0.3, 0.4]], "y": [0], "epochs": 1},
  "compile": {
    "optimizer": "adamw",
    "learning_rate": 0.001,
    "loss": "sparse_categorical_crossentropy",
    "metrics": ["accuracy", "precision", "recall", "f1_score", "auc"]
  }
}
```

`compile` is merged over the server defaults; `force: true` recompiles a model
that is already compiled. The Keras training history is stored in the job result
and shown in the training detail page with a compact metrics monitor, a
loss-per-epoch chart, a metrics-per-epoch chart and a summary table (latest
value, best value and best epoch for every metric).

The wizard's **Optimizador** selector offers Adam (default), AdamW, SGD, RMSprop,
Nadam, Adagrad, Adadelta, Adamax and Ftrl, plus *Personalizado* to keep the
`compile` JSON in control. The optional **Learning rate** field becomes
`compile.learning_rate`; the sandbox builds the optimizer instance because
Keras' `compile` does not accept a `learning_rate` keyword.

Classification jobs log accuracy, precision, recall, F1 and AUC by default. The
sandbox maps those names to sparse-aware wrappers, so the same metric names work
for binary classifiers and for multiclass classifiers trained with sparse
integer labels (Keras' built-in precision/recall/F1/AUC expect one-hot targets).

For regression, the default compile logs `mae`, `mse`,
`root_mean_squared_error` and `r2_score`. `mean_absolute_percentage_error`
(alias `mape`) remains an opt-in `compile.loss` and/or `compile.metrics` entry,
and the target-metric control offers all of them. Keras logs the metric under
the exact name used in `metrics`, so the control metric must match it. MAPE
divides by the target magnitude: use it with strictly positive targets, and
prefer `mae`/`mse` when `target_normalization` produces values around zero (for
example `standard`).
PyTorch models in the catalog (for example
`MultiBanditNet`) do not define `fit`; use their native `forward`/training methods
instead, because a generic optimizer/loss cannot be inferred from the model alone.

### Docker

`deploy/Dockerfile` bundles the server, the scientific stack and the catalog
sources; `deploy/docker-compose.yml` runs it with the usual `LM_*` settings.

```bash
docker build -f deploy/Dockerfile -t likelihood-catalog .
docker run --rm -p 8000:8000 likelihood-catalog     # http://localhost:8000

# Optional: models that need TensorFlow / PyTorch / scikit-learn
docker build -f deploy/Dockerfile --build-arg INSTALL_FULL_EXTRAS=true -t likelihood-catalog:full .

# Compose (reads a local .env file, if present)
docker compose -f deploy/docker-compose.yml up --build
LM_API_TOKEN=change-me docker compose -f deploy/docker-compose.yml up --build     # protected /api
LM_PORT=9000 docker compose -f deploy/docker-compose.yml up                       # container + published port
```

On a host with an NVIDIA GPU the image must also ship the CUDA libraries and the
container must be granted access to the device:

```bash
# CUDA-enabled TensorFlow (tensorflow[and-cuda]) + `--gpus all`
docker build -f deploy/Dockerfile --build-arg INSTALL_FULL_EXTRAS=true \
  --build-arg INSTALL_CUDA=true -t likelihood-catalog:gpu .
docker run --rm --gpus all -p 8000:8000 likelihood-catalog:gpu

# Compose overlay: builds the CUDA variant and reserves every GPU of the host
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.gpu.yml up --build

# Check that TensorFlow sees the card
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.gpu.yml \
  exec catalog python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

The host needs a recent NVIDIA driver and the [NVIDIA Container
Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
registered with Docker (`sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`).
Without `--gpus all`/the overlay — or with the CPU image — TensorFlow logs
`Could not find cuda drivers on your machine, GPU will not be used` and trains on
the CPU. `deploy/docker-compose.gpu.yml` also documents `TF_NUM_INTRAOP_THREADS`
/ `TF_NUM_INTEROP_THREADS` for many-core hosts.

Notes:

* The image runs as the unprivileged user `likelihood` (uid 1001), so mounted
  model files must be readable by that user.
* Training jobs and their artifacts (`data/output/training`) plus the serving
  store (`data/output/serving`) are written to `/app/data`. The image creates
  that folder owned by uid 1001 and Compose persists it in the `likelihood-data`
  volume. A bind mount there must be writable by uid 1001
  (`sudo chown -R 1001:1001 <host-dir>`), otherwise the first job fails with
  `PermissionError: [Errno 13] Permission denied: '/app/data'`. Point
  `LM_TRAINING_STORE` / `LM_SERVING_STORE` to another writable directory if you
  prefer.
* Runs started from the UI (`/api/playground`, `/invoke` and the sessions) cap
  the number of open descriptors of the child process with
  `LM_PLAYGROUND_FILES` (4096 by default, `0` disables the cap). The
  address-space cap (`LM_PLAYGROUND_MEMORY`) is **disabled by default**:
  importing TensorFlow maps ~2.5 GiB on its own and a CUDA context reserves a
  much larger virtual range, so an `RLIMIT_AS` ceiling makes `pthread_create`
  fail (`Thread tf_data_private_threadpool creation via pthread_create()
  failed`), which killed training jobs on GPU hosts. Set it only for constrained
  deployments (`LM_PLAYGROUND_MEMORY=8192`) and use
  `deploy.resources.limits.memory` in Compose to bound the whole container
  instead.
* The model page submits every invocation as a background job
  (`LM_INVOKE_JOB_TIMEOUT`, 15 min) and polls it, so a cold TensorFlow import
  no longer hits the 60 s limit of the synchronous route. The compose file also
  sets `LM_INVOKE_JOB_RETRIES=1` (retry a timed out job with exponential
  backoff); the code default is `0`.
* Compose mounts `likelihood/models` read-only, which keeps the live catalog
  reload while you edit a model source. Remove the mount to use the copy baked
  into the image.
* `LM_API_TOKEN` stays empty by default (open catalogue). Set it before exposing
  the container beyond localhost.
* The image ships a `HEALTHCHECK` against `/api/health`; `docker ps` shows
  `healthy` once the catalogue is ready.
* Model version history (`GET /api/models/<id>/versions`) is read from `git log`,
  and the build context excludes `.git`, so that endpoint answers `503` inside
  the container. Run the server from a checkout when you need it.

### Environment variables

The server reads optional `LM_*` environment variables (each overridable with
the equivalent `--` CLI flag). They let you secure the API or tune its behaviour:

| Variable | Purpose | Default |
| --- | --- | --- |
| `LM_API_TOKEN` | Protects the `/api` endpoints; clients must send `Authorization: Bearer <token>`. | none |
| `LM_CORS_ORIGINS` | Comma-separated list of origins allowed for CORS. | none |
| `LM_RATE_LIMIT` | Maximum requests per minute per client (`0` disables it). | 0 |
| `LM_TRUST_PROXY` | Trust `X-Forwarded-*` headers when identifying the client address. | false |
| `LM_PLAYGROUND` | Enable the interactive model playground. | true |
| `LM_INVOKE` | Enable invoking model methods (still requires authentication when a token is set). | true |
| `LM_SESSIONS` | Enable long-lived model sessions. | true |
| `LM_SERVING` | Enable Model Serving and Model Monitoring (`0`/`--no-serving` keeps only the catalog). | true |
| `LM_SERVING_STORE` | Directory that keeps `deployments.json` and `events.jsonl`. | `data/output/serving` |
| `LM_SERVING_TIMEOUT` | Default per-request timeout of a deployed endpoint, in seconds (capped by `LM_INVOKE_MAX_TIMEOUT`). | `LM_INVOKE_TIMEOUT` |
| `LM_SERVING_CONCURRENCY` | Default simultaneous predictions per endpoint. | 1 |
| `LM_SERVING_DEPLOY_TIMEOUT` | Seconds the background saved-model validation/load may take. | 600 |
| `LM_SERVING_WORKERS` | Background workers that validate/load deployments. | 2 |
| `LM_SERVING_MAX_EVENTS` | Inference events kept in memory and reloaded from the log. | 20000 |
| `LM_SERVING_LOG_INPUTS` | Store a short input/output preview in each monitoring event (`0` disables it). | true |
| `LM_TRAINING_STORE` | Directory that keeps `jobs.json` and the `artifacts/` folder of the training jobs. | `data/output/training` |
| `LM_PLAYGROUND_MEMORY` | Address space (MiB) each sandboxed model process may map; `0` disables the cap (recommended on GPU hosts, where CUDA reserves a large virtual range). | 0 |
| `LM_PLAYGROUND_FILES` | Open file descriptors each sandboxed model process may hold; `0` disables the cap. | 4096 |
| `LM_INVOKE_TIMEOUT` | Seconds a synchronous `/invoke` or session call may take. | 60 |
| `LM_INVOKE_JOB_TIMEOUT` | Seconds a background invocation (`/invoke/jobs`) may take. | 900 |
| `LM_INVOKE_MAX_TIMEOUT` | Upper bound of the `timeout` a client may request in the body. | 3600 |
| `LM_INVOKE_JOB_RETRIES` | Retries of a background invocation that timed out or whose worker died (`0` disables them). | 0 |
| `LM_INVOKE_JOB_BACKOFF` / `LM_INVOKE_JOB_BACKOFF_MAX` | First pause (seconds) between retries and its ceiling; the pause doubles on every attempt. | 2 / 30 |
| `LM_JOBS_WORKERS` | Number of workers for asynchronous playground jobs. | 2 |
| `LM_CATALOG_TTL` | Cache time to live, in seconds, before the catalog is re-introspected. | 2 |
| `LM_LOAD_ROOT` | Directory the "Examinar…" browser starts at and can never leave. | repository root |
| `LM_LOAD_RESTRICT` | Reject `POST /load` paths outside `LM_LOAD_ROOT`. | on when `LM_LOAD_ROOT` is set |
| `LM_FILE_BROWSER` | Serve the `GET /api/files` browser used by the "Examinar…" dialog. | true |
| `LM_FILE_BROWSER_LIMIT` | Maximum number of entries returned by one directory listing. | 1000 |
| `LM_GZIP_MIN_BYTES` | Minimum response size (bytes) before gzip compression. | 1024 |
| `LM_HOST` / `LM_PORT` | Bind address and port (equivalently `SERVER_HOST` / `SERVER_PORT`). | `127.0.0.1` / `8000` |

Set `LM_API_TOKEN` to expose the catalogue over a network, then hand it to clients
as a bearer token. Every other variable is optional and follows the same `LM_*`
naming convention.

### Overriding environment variables

Every `LM_*` environment variable can be overridden on the command line with
the equivalent flag, which takes precedence over the environment. The same
flags can also be passed directly to `uvicorn`:

```bash
# Prefer the API token over any LM_API_TOKEN set in the shell
python3 server/server_fastapi.py --token <my-secret-token>

# Allow the frontend on *.example.com (overrides LM_CORS_ORIGINS)
python3 server/server_fastapi.py --cors-origin http://*.example.com

# Rate limit every client to 60 requests/minute (overrides LM_RATE_LIMIT)
python3 server/server_fastapi.py --rate-limit 60

# Trust the reverse proxy (overrides LM_TRUST_PROXY)
python3 server/server_fastapi.py --trust-proxy

# Disable the playground and invoke (overrides LM_PLAYGROUND=0 / LM_INVOKE=0)
python3 server/server_fastapi.py --no-playground --no-invoke

# Disable gzip compression (overrides LM_GZIP_MIN_BYTES=0)
python3 server/server_fastapi.py --no-compression
```

The negated flags (`--no-playground`, `--no-invoke`, `--no-serving`) turn a feature
off; the equivalent environment variables do the same with a value of `0`
(`LM_PLAYGROUND=0`, `LM_INVOKE=0`, `LM_SESSIONS=0`, `LM_SERVING=0`).

### Endpoints

Beyond the browser pages, the server exposes these JSON endpoints:

```text
GET  /api/categories
GET  /api/models                   # ?q=&category=&tags=&limit=&offset= -> tag_facets included
GET  /api/search                   # autocomplete: ?q=&category=&tags=&limit=
POST /api/search                   # legacy search (deprecated)
GET  /api/models/{id}/related
GET  /api/models/{id}/source
GET  /api/models/{id}/versions
POST /api/models/{id}/load
POST /api/models/{id}/invoke
POST /api/models/{id}/invoke/jobs     # asynchronous call -> 202 + job_id
POST /api/models/{id}/sample
POST /api/playground
GET  /api/playground/jobs
POST /api/playground/jobs
GET  /api/playground/jobs/{job_id}
DELETE /api/playground/jobs/{job_id}
GET  /api/jobs                        # every job (?kind=invoke|playground)
GET  /api/jobs/{job_id}
DELETE /api/jobs/{job_id}
GET  /api/models/{id}/sessions
POST /api/models/{id}/sessions
POST /api/sessions/{session_id}/invoke
DELETE /api/sessions/{session_id}
GET  /api/notebook
```

Model Serving and Model Monitoring add:

```text
GET    /api/serving/overview
GET    /api/serving/models                     # model instances (unique model_id)
POST   /api/serving/models                     # register an instance -> 201
GET    /api/serving/models/{model_id}
GET    /api/serving/endpoints                  # ?q=&status=&model_id=&model_type_id=
POST   /api/serving/endpoints                  # deploy -> 202
POST   /api/serving/validate                   # validate without creating
GET    /api/serving/endpoints/{id}
GET    /api/serving/endpoints/{id}/docs        # generated code samples/schema
GET    /api/serving/endpoints/{id}/events      # ?limit=&status=
POST   /api/serving/endpoints/{id}/predict     # inference
POST   /api/serving/endpoints/{id}/stop
POST   /api/serving/endpoints/{id}/restart
POST   /api/serving/endpoints/{id}/start       # alias of restart
DELETE /api/serving/endpoints/{id}             # deployment + its metrics
DELETE /api/serving/endpoints/{id}/metrics     # metrics only (manual cleanup)
DELETE /api/monitoring/endpoints/{id}/metrics  # alias

GET    /api/monitoring/overview                # ?range=&start=&end=&model_id=&endpoint_id=
GET    /api/monitoring/endpoints               # per-endpoint aggregates
GET    /api/monitoring/models                  # per-model aggregates
GET    /api/monitoring/events                  # ?range=&status=&limit=&offset=
GET    /api/monitoring/endpoints/{id}          # endpoint-level analytics + history
DELETE /api/monitoring/endpoints/{id}/metrics  # alias of the serving cleanup
GET    /api/monitoring/resources               # host sample / explicit limitation
```

`range` accepts `1h`, `24h`, `7d`, `30d` or `custom` (then `start`/`end` are
ISO-8601 or epoch seconds). The monitoring answers aggregate `events.jsonl`; no
metric is generated when there is no traffic.

### Deploying and invoking an endpoint

```bash
# 1. Deploy a method of the catalog (the backend validates the constructor values)
#    and creates a unique model instance automatically.
curl -s -X POST localhost:8000/api/serving/endpoints \
  -H 'Content-Type: application/json' \
  -d '{
        "model_type_id": "HMM",
        "method": "forward",
        "endpoint_name": "hmm-forward",
        "parameters": {"n_states": 3},
        "config": {"timeout_seconds": 60, "max_concurrency": 2},
        "load": {"enabled": false}
      }'

# 1b. Or register an instance explicitly and deploy several endpoints with it:
curl -s -X POST localhost:8000/api/serving/models \
  -H 'Content-Type: application/json' \
  -d '{"model_type_id": "HMM", "parameters": {"n_states": 3}}'
# then POST /api/serving/endpoints with {"model_id": "mdl-…", ...}

# 2. Poll until status is running
curl -s localhost:8000/api/serving/endpoints/hmm-forward

# 3. Call it with the single-argument shorthand, `inputs` or `arguments`
curl -s -X POST localhost:8000/api/serving/endpoints/hmm-forward/predict \
  -H 'Content-Type: application/json' \
  -d '{"input": [0, 1, 2, 1, 0]}'

# 4. Generated API documentation (Python, cURL, JavaScript, HTTP)
curl -s localhost:8000/api/serving/endpoints/hmm-forward/docs

# 5. Monitoring
curl -s 'localhost:8000/api/monitoring/overview?range=24h'
```

A deployment created with `load.enabled=true` stores the loader and path, calls the
existing saved-model loader during deployment, and uses that loaded instance for
every prediction. The path may be a `.pkl`, `.keras`, `.h5`, `.zip` file or a
component directory; an adjacent `config.json`/`artifact.json` is **not** required
to load it — those files are only used to infer constructor values for the payload
example. If a declared loader cannot consume a bare `.pkl` or `.keras` file, the
sandbox makes a last-resort direct pickle/Keras load. `loaded_artifact` in the
endpoint payload records the loader, path, type and load time. Set `LM_API_TOKEN`
to require `Authorization: Bearer <token>` on every serving and monitoring route
(the generated docs include the header).

### Long running calls

A model that imports TensorFlow needs minutes on a cold container, which does
not fit in one request. Every call accepts a `timeout` (seconds, capped by
`LM_INVOKE_MAX_TIMEOUT`) and `POST /api/models/{id}/invoke/jobs` runs it in the
background with `LM_INVOKE_JOB_TIMEOUT` (900 s by default):

```bash
curl -s -X POST localhost:8000/api/models/Arima/invoke/jobs \
  -H 'Content-Type: application/json' \
  -d '{"method": "fit", "arguments": {"data": [...]}, "timeout": 900}'
# {"success": true, "job_id": "…", "status": "pending", "poll_url": "/api/jobs/…"}

curl -s localhost:8000/api/jobs/<job_id>    # poll until status is final
```

`LM_INVOKE_JOB_RETRIES` retries a job that timed out (or whose worker died)
with exponential backoff (`LM_INVOKE_JOB_BACKOFF`, capped by
`LM_INVOKE_JOB_BACKOFF_MAX`) and doubles the time budget on every attempt. The
model page uses this endpoint automatically, so its progress survives a page
reload.

When `LM_API_TOKEN` is set, every `/api` route requires a valid bearer token.

Notebooks are generated from the same introspection catalog:

```bash
python3 server/notebook_generator.py --all
python3 server/notebook_generator.py --single Arima
python3 server/notebook_generator.py --category deep
python3 server/notebook_generator.py --list
```

Each notebook includes the documentation, the parameter table, an executable
example and `ipywidgets` controls derived from the constructor signature.

## Running the tests

```bash
python3 -m pytest tests/test_server_core.py -v    # catalog, coercion and invoke helpers
python3 -m pytest tests/test_server_fastapi.py -v # FastAPI server, API and playground
python3 -m pytest tests/test_serving.py -v        # serving lifecycle, inference, docs and monitoring
python3 -m pytest tests/test_training.py -v       # training jobs, constructor resolution and artifacts
python3 -m pytest tests/test_training_datasets.py -v # CSV/XLSX/Parquet loading and column selection
python3 -m pytest tests/test_hmm.py -v            # model tests (requires the full extras)
```

`tests/test_serving.py` builds the app over a temporary introspected model package
and exercises deployment, prediction, the generated docs, saved-model loading,
stop/restart/delete and the monitoring aggregates through `httpx.ASGITransport`
(``TestClient`` is not used because the pinned Starlette predates the installed
httpx).

`tests/test_server_fastapi.py` drives the FastAPI application through its
`TestClient` (install the `tests` extra for `pytest` and `httpx`). It covers the
browser pages, static assets, JSON projections, caching (`ETag`s, `If-None-Match`
lists, `If-Modified-Since`), error pages, the OpenAPI document, `HEAD` and gzip,
the security headers, the Prometheus endpoint, the playground subprocess,
asynchronous jobs (including cancellation), method invocation (including
`input_shape_parm`, tuple conversion and session rebuilds), authentication, the
cache policy of token protected answers, rate limiting and CORS.

