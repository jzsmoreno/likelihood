"""Tests for the framework-independent domain layer (:mod:`server_core`).

The HTTP surface lives in ``tests/test_server_fastapi.py``; this module covers the
catalog/introspection helpers, the JSON coercion rules, pagination, static asset resolution, the
rate limiter, the metrics and the invoke bootstrap contracts that are easy to regress.
"""

from __future__ import annotations

import io
import json
import os
import pickle
import re
import sys
import tempfile
import textwrap
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = REPO_ROOT / "server"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SERVER_DIR))

import model_catalog  # noqa: E402
import server_core as core  # noqa: E402
import training_metrics  # noqa: E402


@pytest.mark.parametrize(
    ("kind", "type_hint", "value", "expected"),
    [
        ("int", "int", "3", 3),
        ("int", "int", 3.0, 3),
        ("int", "int", 3, 3),
        ("float", "float", "2.5", 2.5),
        ("float", "float", 2, 2.0),
        ("bool", "bool", "true", True),
        ("bool", "bool", "no", False),
        ("bool", "bool", 1, True),
        ("str", "str", "softmax", "softmax"),
        ("text", "Path", "models", "models"),
        ("raw", "list", [1, 2], [1, 2]),
        ("raw", "dict", {"a": 1}, {"a": 1}),
    ],
)
def test_coerce_playground_value_accepts_json(kind, type_hint, value, expected):
    field = {"name": "value", "kind": kind, "type": type_hint, "required": True}
    assert core.coerce_playground_value(field, value) == expected


@pytest.mark.parametrize(
    ("kind", "type_hint", "value"),
    [
        ("int", "int", "abc"),
        ("int", "int", True),
        ("int", "int", 1.5),
        ("float", "float", "inf"),
        ("bool", "bool", "maybe"),
        ("str", "str", 3),
        ("raw", "np.ndarray", "matrix"),
        ("raw", "np.ndarray", []),
    ],
)
def test_coerce_playground_value_rejects_invalid_values(kind, type_hint, value):
    field = {"name": "value", "kind": kind, "type": type_hint, "required": True}
    with pytest.raises(ValueError):
        core.coerce_playground_value(field, value)


def test_parse_pagination():
    assert core.parse_pagination({}) == (None, 0)
    assert core.parse_pagination({"limit": ["2"], "offset": ["3"]}) == (2, 3)
    with pytest.raises(ValueError):
        core.parse_pagination({"limit": ["0"]})
    with pytest.raises(ValueError):
        core.parse_pagination({"limit": ["9999"]})
    with pytest.raises(ValueError):
        core.parse_pagination({"offset": ["-1"]})


def test_constructor_samples_include_the_auto_classifier_shape():
    model = next(item for item in core.CATALOG if item["id"] == "AutoClassifier")
    samples = core.constructor_samples(model)
    assert samples["input_shape_parm"] == 4
    assert samples["num_classes"] >= 2
    assert samples["activation"]


def test_invoke_spec_is_json_ready_for_every_model():
    for model in core.CATALOG:
        spec = core.invoke_spec(model)
        json.dumps(spec)
        for method in spec["methods"]:
            for field in method["fields"]:
                assert field["name"]
                assert "type" in field and "sample" in field


def test_generated_notebook_does_not_append_the_source():
    import notebook_generator

    notebook = notebook_generator.build_notebook(core.CATALOG[0])
    tags = [cell.get("metadata", {}).get("tags", []) for cell in notebook["cells"]]
    assert not any("source" in cell_tags for cell_tags in tags)
    assert notebook["cells"][-1]["cell_type"] == "code"


def test_auto_classifier_exposes_the_modern_loader():
    model = next(item for item in core.CATALOG if item["id"] == "AutoClassifier")
    loader = core.resolve_loader(model, "load")
    assert loader["requires_instance"] is False
    assert loader["path_parameter"] == "filepath"
    assert loader.get("module", "").endswith("_autoencoders")
    assert core.load_spec(model)["loadable"] is True


def test_catalog_exposes_a_loader_for_every_persistable_model():
    """Every model with a checkpoint API is advertised as loadable."""
    loaders = {
        model["id"]: [loader["name"] for loader in model["loaders"]] for model in core.CATALOG
    }
    assert loaders["HMM"] == ["load_model"]
    assert loaders["Arima"] == ["load_model"]
    assert loaders["FourierRegression"] == ["load_model"]
    assert loaders["AutoClassifier"] == ["load"]
    assert loaders["EnsembleClassifier"] == ["load"]
    assert loaders["SimulationEngine"] == ["load"]
    assert loaders["GANRegressor"] == ["load_model"]
    assert loaders["MultiBanditNet"] == ["load"]
    assert loaders["ActionSpace"] == ["load"]


def test_models_without_a_checkpoint_are_not_advertised_as_loadable():
    """Callbacks, live objects and dataset-derived state are not checkpoints."""
    models = {model["id"]: model for model in core.CATALOG}
    for model_id in ("EarlyStopping", "AutoQL", "Env", "GetInsights", "OptionCriticEnv"):
        assert models[model_id]["loaders"] == [], model_id
        assert core.load_spec(models[model_id])["loadable"] is False


def test_dummy_json_value_shapes_payloads_from_the_constructor():
    matrix = core.dummy_json_value("X", "np.ndarray", {"window": 4, "n_features": 3})
    assert len(matrix) == 4
    assert all(len(row) == 3 for row in matrix)
    sequence = core.dummy_json_value("sequence", "list", {"n_observations": 3})
    assert sequence and all(isinstance(item, int) and 0 <= item < 3 for item in sequence)
    shape = core.dummy_json_value("input_shape", "tuple", {})
    assert shape and all(isinstance(item, int) for item in shape)


def test_dummy_json_value_reads_the_input_shape_parameter():
    """``input_shape_parm`` is the name several models use for their feature count."""
    matrix = core.dummy_json_value("X", "np.ndarray", {"input_shape_parm": 4})
    assert matrix and all(len(row) == 4 for row in matrix)
    # The sample must not be clamped to the small generic demo width.
    wide = core.dummy_json_value("X", "np.ndarray", {"input_shape_parm": 30})
    assert wide and all(len(row) == 30 for row in wide)


def test_tensor_arguments_are_jsonable_and_sampled_as_matrices():
    """``torch.Tensor``/``tf.Tensor`` are containers: the sandbox converts the list."""
    parameter = _parameter("state", "torch.Tensor", None, required=True, sample="None")
    assert core.parameter_is_jsonable(parameter) is True
    matrix = core.dummy_json_value("state", "torch.Tensor", {"state_dim": 4})
    assert len(matrix) >= 2
    assert all(len(row) == 4 for row in matrix)
    method = {
        "name": "forward",
        "signature": "forward(state: torch.Tensor, multiple_option: bool = False)",
        "parameters": [parameter],
        "kind": "method",
        "inherited": False,
    }
    assert core.method_is_jsonable(method) is True
    arguments = core.sample_arguments({"parameters": [parameter]}, method, {"state_dim": 4})
    assert arguments["state"] == matrix


def test_multi_bandit_network_exposes_forward():
    """The torch model is invokable now that tensor arguments can travel as JSON."""
    entry = next(model for model in core.CATALOG if model["id"] == "MultiBanditNet")
    names = [method["name"] for method in core.invokable_methods(entry)]
    assert "forward" in names
    assert "save" not in names  # side effects stay blocked
    forward = core.find_method(entry, "forward")
    arguments = core.sample_arguments(entry, forward, core.constructor_samples(entry))
    state = arguments["state"]
    assert len(state) >= 2 and all(len(row) == 4 for row in state)


@pytest.mark.parametrize(
    "type_hint,default,expected",
    [
        ("str", "softmax", "softmax"),
        ("str", "leaky_relu", "leaky_relu"),
        ("str", "''", ""),
        ("str", "nn.SELU()", None),
        ("list", "np.array([])", None),
    ],
)
def test_source_expression_defaults_are_ignored(type_hint, default, expected):
    """A default that JSON cannot carry falls back to the generated sample."""
    parameter = _parameter("activation", type_hint, default)
    assert core.playground_fields({"parameters": [parameter]})[0]["default"] == expected


def _displayed(field):
    """Value the Playground renders for ``field`` (models/preview.js:fieldControl)."""
    value = field["default"]
    if value is None and field["required"]:
        value = field["sample"]
    return value


def _parameter(name, type_hint, default, required=False, sample="9"):
    return {
        "name": name,
        "type": type_hint,
        "default": default,
        "required": required,
        "kind": "positional" if required else "keyword_only",
        "variadic": False,
        "description": "",
        "widget": core.guess_widget(type_hint),
        "sample": sample,
    }


@pytest.mark.parametrize(
    "type_hint,default,expected",
    [
        ("int", "4", 4),
        ("int", "0", 0),
        ("float", "2.5", 2.5),
        ("bool", "False", False),
        ("bool", "True", True),
        ("str", "''", ""),
        ("list", "[]", []),
        ("dict", "{}", {}),
    ],
)
def test_declared_defaults_are_never_overridden(type_hint, default, expected):
    """Neither the hardcoded name samples nor the recorded sample win over a default."""
    parameter = _parameter("n_states", type_hint, default)
    field = core.playground_fields({"parameters": [parameter]})[0]
    assert field["default"] == expected
    assert field["sample"] == expected


def test_optional_parameters_without_a_default_are_left_empty():
    """The Playground shows nothing, so no invented value is suggested."""
    parameter = _parameter("dropout", "float", None, sample="0.1")
    field = core.playground_fields({"parameters": [parameter]})[0]
    assert field["default"] is None
    assert field["sample"] is None
    method = {
        "name": "train",
        "signature": "train(dropout: float = 0.1)",
        "parameters": [parameter],
        "kind": "method",
        "inherited": False,
    }
    assert core.sample_arguments({"parameters": [parameter]}, method) == {}


def test_catalog_examples_mirror_the_playground_defaults():
    """Every dummy argument equals the value shown for the same parameter."""
    for model in core.CATALOG:
        context = core.constructor_samples(model)
        playground = {field["name"]: _displayed(field) for field in core.playground_fields(model)}
        for method in core.invokable_methods(model):
            arguments = core.sample_arguments(model, method, context)
            for field in core.method_fields(method, context):
                expected = _displayed(field)
                name = field["name"]
                if expected is None:
                    assert name not in arguments, (model["id"], method["name"], name)
                else:
                    assert arguments[name] == expected, (model["id"], method["name"], name)
                if name in playground:
                    assert playground[name] == expected, (model["id"], method["name"], name)


def test_resolve_asset_blocks_traversal():
    assert core.resolve_asset("/") is not None
    assert core.resolve_asset("/../server_core.py") is None
    assert core.resolve_asset("/.env") is None


def test_content_type_for():
    assert core.content_type_for(core.INDEX_FILE) == "text/html; charset=utf-8"
    assert core.content_type_for(Path("favicon.svg")) == "image/svg+xml; charset=utf-8"
    assert core.content_type_for(Path("model.ipynb")) == ("application/x-ipynb+json; charset=utf-8")


def test_tag_links_point_to_the_catalogue_filter():
    assert core.tag_url("Deep Learning") == "/?tag=Deep%20Learning"
    assert core.tag_url("Time Series", "/?category=x") == "/?tag=Time%20Series"
    html = core.tags_html({"tags": ["Regression", "Time Series"]})
    assert html.count('class="tag"') == 2
    assert 'href="/?tag=Regression"' in html


def test_related_section_explains_the_match():
    model = {
        "id": "Base",
        "icon": "🧪",
        "title": "Base",
        "category_label": "Testing",
        "short_description": "Sonda de prueba",
    }
    html = core.related_html([{"model": model, "score": 3, "shared_tags": ["Regression"]}])
    assert 'id="relacionados"' in html
    assert 'class="related-card" href="/preview/Base"' in html
    assert "Comparte: Regression" in html
    assert core.related_html([]) == ""


def test_model_brief_exposes_the_import_statement():
    model = next(item for item in core.CATALOG if item["id"] == "Arima")
    brief = core.model_brief(model)
    assert brief["import_statement"] == model["import_statement"]
    assert brief["model_type_id"] == model["id"]


def test_endpoint_label_bounds_serving_and_monitoring_ids():
    """Model/deployment ids must not become unbounded Prometheus labels."""
    assert (
        core.endpoint_label("GET", "/api/serving/models/mdl-123")
        == "GET /api/serving/models/<model_id>"
    )
    assert (
        core.endpoint_label("DELETE", "/api/serving/endpoints/hmm-a/metrics")
        == "DELETE /api/serving/endpoints/<endpoint_id>/metrics"
    )
    assert (
        core.endpoint_label("DELETE", "/api/monitoring/endpoints/hmm-a/metrics")
        == "DELETE /api/monitoring/endpoints/<endpoint_id>/metrics"
    )
    assert (
        core.endpoint_label("GET", "/api/serving/endpoints/hmm-a/")
        == "GET /api/serving/endpoints/<endpoint_id>"
    )


def test_rate_limiter_and_metrics():
    limiter = core.RateLimiter(2)
    assert limiter.hit("client") is None
    assert limiter.hit("client") is None
    assert limiter.hit("client") is not None
    limiter.reset()
    assert limiter.hit("client") is None

    metrics = core.Metrics()
    metrics.record("GET /api/health", 200, 0.01)
    metrics.record("GET /api/health", 500, 0.02)
    snapshot = metrics.snapshot()
    assert snapshot["total_requests"] == 2
    assert snapshot["total_errors"] == 1
    assert snapshot["endpoints"]["GET /api/health"]["count"] == 2


def test_metrics_prometheus_exposition():
    metrics = core.Metrics()
    metrics.record("GET /api/models/<model_id>", 200, 0.02)
    metrics.record("GET /api/models/<model_id>", 500, 0.01)
    text = metrics.prometheus()
    assert "# TYPE likelihood_uptime_seconds gauge" in text
    assert "# TYPE likelihood_requests_total counter" in text
    assert 'likelihood_requests_total{endpoint="GET /api/models/<model_id>"} 2' in text
    assert 'likelihood_request_errors_total{endpoint="GET /api/models/<model_id>"} 1' in text
    assert 'likelihood_responses_total{status="500"} 1' in text
    assert 'quantile="0.5"' in text and 'quantile="0.95"' in text
    assert text.endswith("\n")

    escaped = core.Metrics()
    escaped.record('GET "/x\\y"', 200, 0.01)
    # Backslashes and quotes of the label value are escaped for Prometheus.
    assert 'endpoint="GET \\"/x\\\\y\\""' in escaped.prometheus()


def test_related_models_scores_shared_tags_above_the_category():
    def entry(identifier, category, tags):
        return {"id": identifier, "title": identifier, "category": category, "tags": tags}

    base = entry("Base", "regression", ["Time Series"])
    sibling = entry("Sibling", "regression", [])
    cousin = entry("Cousin", "deep", ["Time Series"])

    ranked = model_catalog.related_models([base, sibling, cousin], base)
    assert [item["model"]["id"] for item in ranked] == ["Cousin", "Sibling"]
    assert ranked[0]["score"] == 2 and ranked[0]["shared_tags"] == ["Time Series"]
    assert ranked[1]["score"] == 1 and ranked[1]["shared_tags"] == []
    assert (
        model_catalog.related_models([base, sibling, cousin], base, limit=1)[0]["model"] == cousin
    )
    assert model_catalog.related_models([base], base) == []


def test_related_models_of_the_real_catalog():
    model = next(item for item in core.CATALOG if item["id"] == "Arima")
    related = model_catalog.related_models(core.CATALOG, model, limit=4)
    assert all(item["model"]["id"] != "Arima" for item in related)
    scores = [item["score"] for item in related]
    assert scores == sorted(scores, reverse=True)
    assert all(score >= 1 for score in scores)


def test_job_queue_cancel_stops_the_remaining_runs(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow_run(model, parameters):
        started.set()
        release.wait(10)
        return {"type": "Fake", "repr": "Fake()"}

    monkeypatch.setattr(core, "run_playground", slow_run)
    queue = core.JobQueue(workers=1)
    runs = [{"model": {"id": "Fake"}, "parameters": {}} for _ in range(3)]
    job = queue.submit(runs)
    try:
        assert started.wait(10)
        cancelled = queue.cancel(job.id)
        assert cancelled is job
        assert job.cancel_requested is True
        release.set()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not job.done:
            time.sleep(0.02)
        assert job.status == "cancelled"
        assert len(job.results) == 1  # the run in flight finishes, the rest never start
        assert job.active is False and job.to_dict()["cancel_requested"] is True
        assert queue.forget(job.id) is job
        assert queue.get(job.id) is None
        assert queue.cancel("missing") is None
    finally:
        release.set()
        queue.shutdown()


def test_parameters_signature_is_order_independent():
    # The session rebuild compares constructor values, never raw payload order.
    assert core.parameters_signature({"input_shape_parm": 4, "units": 8}) == (
        core.parameters_signature({"units": 8, "input_shape_parm": 4})
    )
    assert core.parameters_signature({"input_shape_parm": 4}) != (
        core.parameters_signature({"input_shape_parm": 6})
    )


def test_invoke_bootstrap_contracts():
    # The child interpreter must keep the shape/tuple/rebuild behaviour in sync.
    assert "constructor_parameters" in core._SANDBOX_PRELUDE
    assert "tuple(value)" in core._SANDBOX_PRELUDE
    assert "_NO_AUTO_BUILD" in core._SANDBOX_PRELUDE
    assert "_mark_prepared" in core._SANDBOX_PRELUDE
    assert '"numpy"' in core._SANDBOX_PRELUDE
    assert "instance = _build()" in core._SESSION_BOOTSTRAP


def test_memory_mapping_errors_point_at_the_playground_limit():
    # A low RLIMIT_AS makes TensorFlow fail while mapping its shared objects.
    message = core.friendly_invocation_error(
        "ImportError: libtensorflow_cc.so.2: failed to map segment from shared object"
    )
    assert "LM_PLAYGROUND_MEMORY" in message
    assert message.startswith("ImportError: libtensorflow_cc.so.2")
    # Unrelated errors are reported untouched.
    assert core.friendly_invocation_error("KeyError: 'missing'") == "KeyError: 'missing'"


def test_thread_creation_errors_point_at_the_sandbox_limits():
    # A CUDA context plus one thread per core exhausts RLIMIT_AS and
    # pthread_create returns EAGAIN; the abseil "high fd" line is the tail of the
    # abort when RLIMIT_NOFILE is 128 (the old sandbox default).
    thread = core.friendly_invocation_error(
        "Check failed: ret == 0 (11 vs. 0) Thread tf_data_private_threadpool "
        "creation via pthread_create() failed."
    )
    assert "LM_PLAYGROUND_FILES" in thread
    assert "LM_PLAYGROUND_MEMORY" in thread
    assert thread.startswith("Check failed: ret == 0")

    high_fd = core.friendly_invocation_error(
        "[symbolize_elf.inc : 379] RAW: Unable to get high fd: rc=0, limit=128"
    )
    assert "LM_PLAYGROUND_FILES" in high_fd
    assert high_fd.startswith("[symbolize_elf.inc : 379]")


def test_sandbox_memory_leaves_room_for_tensorflow():
    # Importing TensorFlow maps ~2.5 GiB of address space before any model is
    # built, so a configured default must stay above the 2 GiB ceiling that used
    # to break every TensorFlow invocation. ``0`` means "no limit" and is also
    # valid: a CUDA context reserves a much larger virtual range (and
    # RLIMIT_AS makes pthread_create fail on GPU hosts).
    assert core.PLAYGROUND_MEMORY_MB == 0 or core.PLAYGROUND_MEMORY_MB >= 4096
    assert core.playground_limits()["memory"] == core.PLAYGROUND_MEMORY_MB * 1024 * 1024


def test_sandbox_file_limit_leaves_room_for_tensorflow():
    # TensorFlow/abseil need more than the old 128 ceiling, which made abseil
    # report "Unable to get high fd ... limit=128" while symbolizing the abort.
    assert core.PLAYGROUND_MAX_FILES == 0 or core.PLAYGROUND_MAX_FILES >= 1024
    assert core.playground_limits()["files"] == core.PLAYGROUND_MAX_FILES


def test_requested_timeout_accepts_and_bounds_the_budget():
    assert core.requested_timeout({}, 60) == 60
    assert core.requested_timeout({"timeout": ""}, 60) == 60
    assert core.requested_timeout({"timeout": 300}, 60) == 300
    assert core.requested_timeout({"timeout_seconds": "12"}, 60) == 12
    with pytest.raises(core.ValidationError):
        core.requested_timeout({"timeout": 0}, 60)
    with pytest.raises(core.ValidationError):
        core.requested_timeout({"timeout": "abc"}, 60)
    with pytest.raises(core.ValidationError):
        core.requested_timeout({"timeout": core.INVOKE_MAX_TIMEOUT + 1}, 60)


def wait_for_job(queue: core.JobQueue, job: core.PlaygroundJob, timeout: float = 10.0):
    """Block until ``job`` reaches a final state (the tests run it in a pool)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not job.done:
        time.sleep(0.01)
    assert job.done, f"el job {job.id} no terminó a tiempo"
    return job


def test_invoke_job_runs_with_its_own_timeout(monkeypatch):
    timeouts = []

    def fake_run(model, method, parameters, arguments, timeout=None, load=None):
        timeouts.append(timeout)
        return {"method": method["name"], "result": 7, "elapsed": 0.01}

    monkeypatch.setattr(core, "run_invoke", fake_run)
    queue = core.JobQueue(workers=1)
    try:
        job = queue.submit_invoke(
            {"id": "Fake", "name": "Fake", "module": "fake"},
            {"name": "add"},
            {},
            {},
            timeout=900,
        )
        wait_for_job(queue, job)
    finally:
        queue.shutdown()
    assert job.kind == "invoke"
    assert job.status == "succeeded"
    assert timeouts == [900]
    result = job.to_dict()["results"][0]
    assert result["success"] is True
    assert result["method"] == "add"
    assert result["result"] == 7


def test_invoke_job_retries_a_timeout_with_exponential_backoff(monkeypatch):
    timeouts = []

    def flaky_run(model, method, parameters, arguments, timeout=None, load=None):
        timeouts.append(timeout)
        if len(timeouts) == 1:
            raise core.InvocationError("La llamada superó el límite de 10 segundos", status=504)
        return {"method": method["name"], "result": 1}

    monkeypatch.setattr(core, "run_invoke", flaky_run)
    monkeypatch.setattr(core, "INVOKE_JOB_RETRIES", 2)
    monkeypatch.setattr(core, "INVOKE_JOB_BACKOFF", 0.0)
    queue = core.JobQueue(workers=1)
    try:
        job = queue.submit_invoke(
            {"id": "Fake", "name": "Fake", "module": "fake"},
            {"name": "add"},
            {},
            {},
            timeout=10,
        )
        wait_for_job(queue, job)
    finally:
        queue.shutdown()
    assert job.status == "succeeded"
    assert job.attempts == 2
    assert timeouts == [10, 20]  # every retry doubles the time budget


def test_invoke_job_does_not_retry_model_errors(monkeypatch):
    calls = []

    def broken_run(model, method, parameters, arguments, timeout=None, load=None):
        calls.append(timeout)
        raise core.InvocationError("ValueError: datos inválidos", status=422)

    monkeypatch.setattr(core, "run_invoke", broken_run)
    monkeypatch.setattr(core, "INVOKE_JOB_RETRIES", 3)
    monkeypatch.setattr(core, "INVOKE_JOB_BACKOFF", 0.0)
    queue = core.JobQueue(workers=1)
    try:
        job = queue.submit_invoke(
            {"id": "Fake", "name": "Fake", "module": "fake"},
            {"name": "add"},
            {},
            {},
            timeout=30,
        )
        wait_for_job(queue, job)
    finally:
        queue.shutdown()
    assert job.status == "failed"
    assert len(calls) == 1
    assert job.results[0]["status"] == 422


def test_session_build_uses_the_requested_timeout(monkeypatch):
    waited = []
    created = []

    class StubSession:
        def __init__(self, session_id, model, parameters, process, timeout, load=None):
            self.id = session_id
            self.timeout = timeout
            self.last_used = time.time()
            created.append(timeout)

        def wait_ready(self, timeout=None):
            waited.append(timeout)
            return {}

        def close(self):
            pass

    monkeypatch.setattr(core, "ModelSession", StubSession)
    monkeypatch.setattr(core, "_spawn", lambda script: SimpleNamespace(stdin=io.StringIO()))
    store = core.SessionStore(maximum=1, ttl=10, timeout=60)
    session = store.create(
        {"id": "Fake", "name": "Fake", "module": "fake", "parameters": []}, {}, timeout=600
    )
    assert session.id
    assert created == [600]
    assert waited == [600]  # the old code capped the build at 60 s


def test_invoke_bootstrap_defines_a_working_cohens_kappa_metric():
    """The sandbox compiles ``kappa`` into a sparse-aware Keras metric.

    The metric classes live inside the ``_INVOKE_BOOTSTRAP`` script, so the
    test extracts the real source block instead of duplicating the formula.
    """
    pytest.importorskip("tensorflow")
    import numpy as np

    block = re.search(
        r"^    class _CohenKappa.*?(?=^    output_dim = 0)",
        core._INVOKE_BOOTSTRAP,
        re.S | re.M,
    )
    assert block is not None, "the Keras Cohen's kappa metric is missing"
    assert 'elif key in ("kappa", "cohen_kappa", "cohen_kappa_score"):' in core._INVOKE_BOOTSTRAP

    namespace = {}
    exec(
        "import keras\nimport tensorflow as tf\n" + textwrap.dedent(block.group(0)),
        namespace,
    )
    kappa = namespace["_CohenKappa"]

    def score(y_true, y_pred):
        metric = kappa(2)
        metric.update_state(np.asarray(y_true), np.asarray(y_pred, dtype="float32"))
        return float(metric.result())

    assert score([0, 1, 0, 1], [[0.1], [0.9], [0.2], [0.8]]) == pytest.approx(1.0)
    assert score([0, 0, 1, 1], [[0.9], [0.1], [0.1], [0.9]]) == pytest.approx(0.0)
    assert score([0, 0, 0, 1], [[0.1], [0.2], [0.9], [0.9]]) == pytest.approx(0.5)
    # The sandbox implementation agrees with the server-side reference helper.
    assert score([0, 0, 0, 1], [[0.1], [0.2], [0.9], [0.9]]) == pytest.approx(
        training_metrics.cohens_kappa([0, 0, 0, 1], [0, 0, 1, 1])
    )


def test_normalize_load_path_resolves_training_artifact_directory(tmp_path, monkeypatch):
    """A training artifact folder resolves to the basename loaders expect."""
    monkeypatch.setattr(core, "LOAD_RESTRICT", False)
    artifact = tmp_path / "art-test"
    artifact.mkdir()
    (artifact / "model.pkl").write_bytes(b"pickle")
    (artifact / "artifact.json").write_text(
        json.dumps({"load_path": str(artifact / "model"), "loader": "load"}),
        encoding="utf-8",
    )
    assert core.normalize_load_path(str(artifact)) == str((artifact / "model").resolve())


def test_normalize_load_path_strips_pkl_for_load_model_loaders(tmp_path, monkeypatch):
    """``load_model`` appends .pkl itself; a fallback .pkl path is normalized."""
    monkeypatch.setattr(core, "LOAD_RESTRICT", False)
    artifact = tmp_path / "art-arima"
    artifact.mkdir()
    (artifact / "model.pkl").write_bytes(b"pickle")
    (artifact / "artifact.json").write_text(
        json.dumps({"load_path": str(artifact / "model.pkl"), "loader": "load_model"}),
        encoding="utf-8",
    )
    assert core.normalize_load_path(str(artifact)) == str((artifact / "model").resolve())


def test_normalize_load_path_keeps_component_directories(tmp_path, monkeypatch):
    """Keras component folders without artifact.json keep being directories."""
    monkeypatch.setattr(core, "LOAD_RESTRICT", False)
    components = tmp_path / "components"
    components.mkdir()
    (components / "main_model.keras").write_bytes(b"keras")
    assert core.normalize_load_path(str(components)) == str(components.resolve())


def test_simulationengine_loads_from_training_artifact_folder(tmp_path, monkeypatch):
    """A training artifact folder is resolved before SimulationEngine.load()."""
    from likelihood.models.simulation import SimulationEngine

    monkeypatch.setattr(core, "LOAD_RESTRICT", False)
    artifact = tmp_path / "art-simulation"
    artifact.mkdir()
    with open(artifact / "model.pkl", "wb") as handle:
        pickle.dump(SimulationEngine(use_scaler=False), handle)
    (artifact / "artifact.json").write_text(
        json.dumps(
            {
                "load_path": str(artifact / "model"),
                "loader": "load",
                "files": ["model.pkl"],
            }
        ),
        encoding="utf-8",
    )
    model = core.MODELS_BY_ID["SimulationEngine"]
    prepared = core.prepare_load(
        model,
        {
            "loader": "load",
            "path": str(artifact),
            "parameters": {"use_scaler": False},
        },
    )
    assert prepared["path"] == str((artifact / "model").resolve())
    result = core.run_load(model, prepared, timeout=60)
    assert result["type"] == "SimulationEngine"


def test_rate_limiter_prunes_idle_buckets():
    """Idle buckets are dropped so random client addresses cannot grow the table."""
    limiter = core.RateLimiter(5, window=1.0)
    old = time.monotonic() - 2.0
    for index in range(50):
        limiter._hits[f"client-{index}"] = deque([old])
    limiter._last_prune = old
    assert limiter.hit("fresh") is None
    assert "fresh" in limiter._hits
    assert all(not key.startswith("client-") for key in limiter._hits)


def test_catalog_store_fingerprint_is_cached():
    store = object.__new__(core.CatalogStore)
    store._fingerprint = "cached1234"
    store._catalog = []
    store._mtimes = {}
    assert store.fingerprint == "cached1234"


def test_source_lines_cache_is_keyed_by_mtime():
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
        handle.write("first\n")
        path = handle.name
    try:
        assert model_catalog._source_lines(path)[-1] == "first\n"
        time.sleep(0.01)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("second\n")
        os.utime(path, None)
        assert model_catalog._source_lines(path)[-1] == "second\n"
    finally:
        Path(path).unlink(missing_ok=True)


def test_git_versions_is_cached():
    calls = []

    def fake_git(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(
            returncode=0,
            stdout="abc123def456\x1f2024-01-01T00:00:00+00:00\x1fA. Dev\x1fInitial commit\n",
            stderr="",
        )

    core._GIT_VERSIONS_CACHE.clear()
    original = core._git
    core._git = fake_git
    try:
        first = core.git_versions("likelihood/models", limit=3)
        second = core.git_versions("likelihood/models", limit=3)
        assert first == second
        assert len(calls) == 1  # the second call is served from the cache
        assert first[0]["short_commit"] == "abc123de"
    finally:
        core._git = original
        core._GIT_VERSIONS_CACHE.clear()


def test_model_payload_drops_the_search_haystack():
    model = model_catalog.build_catalog()[0]
    assert "_haystack" in model  # the catalog keeps it for searches
    payload = core.model_payload(model)
    assert "_haystack" not in payload


def test_search_models_uses_the_precomputed_haystack():
    catalog = model_catalog.build_catalog()
    assert all("_haystack" in model for model in catalog)
    matches = model_catalog.search_models(catalog, "arima")
    assert matches
    assert all("arima" in model["_haystack"] for model in matches)
