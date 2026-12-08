#!/usr/bin/env python3
"""Single source of truth for the models shipped with the ``likelihood`` package.

The catalog is built by parsing the package sources with :mod:`ast`.  Nothing is
imported, so the catalog can be generated on any machine -- even when ``numpy``,
``tensorflow`` or ``torch`` are absent -- and there is no hand-maintained JSON
file to drift out of sync with the code.

Only the *layout* of the package is assumed:

* every ``*.py`` module directly under ``likelihood/models`` is a category whose
  name is the module stem (``regression``, ``hmm``, ``ensemble``, ...);
* every non-private module inside a sub-package (``likelihood/models/deep/*.py``)
  belongs to the sub-package category (``deep``).

Everything else -- which classes are models, their parameters, their methods,
their documentation and their source -- is discovered from the code itself.

Usage
-----
>>> from model_catalog import build_catalog
>>> catalog = build_catalog()
>>> catalog[0]["id"], catalog[0]["category"]
('Arima', 'regression')

CLI::

    python3 server/model_catalog.py --list
    python3 server/model_catalog.py --json
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE_DIR = REPO_ROOT / "likelihood" / "models"

# Presentation-only metadata.  Categories themselves are discovered from the
# package layout; anything unknown falls back to ``DEFAULT_CATEGORY``.
CATEGORY_META: Dict[str, Tuple[str, str]] = {
    "regression": ("Regression", "📈"),
    "deep": ("Deep Learning", "🧠"),
    "hmm": ("Hidden Markov Models", "🔮"),
    "ensemble": ("Ensemble", "🔗"),
    "simulation": ("Simulation", "🎯"),
    "environments": ("Reinforcement Learning", "🤖"),
    "utils": ("Utilities", "🧰"),
}
DEFAULT_CATEGORY: Tuple[str, str] = ("Models", "📦")

_SECTION_UNDERLINE = re.compile(r"^-{3,}\s*$")
_SECTION_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9 _/-]*$")
_CAMEL_BOUNDARY = re.compile(r"(.)([A-Z][a-z]+)")
_ACRONYM_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")
_DOTTED = re.compile(r"\s*\.\s*")


def split_identifier(name: str) -> str:
    """Turn a CamelCase identifier into a human readable title.

    ``FourierRegression`` -> ``Fourier Regression``, ``HMM`` -> ``HMM``.
    """
    spaced = _CAMEL_BOUNDARY.sub(r"\1 \2", name)
    spaced = _ACRONYM_BOUNDARY.sub(r"\1 \2", spaced)
    return spaced.strip()


def category_meta(category: str) -> Tuple[str, str]:
    """Return the ``(label, icon)`` pair used to present ``category``."""
    return CATEGORY_META.get(category, DEFAULT_CATEGORY)


def dedent_lines(text: str) -> List[str]:
    """``textwrap.dedent``-like helper that tolerates blank first lines."""
    lines = text.expandtabs().splitlines()
    indents = [len(line) - len(line.lstrip()) for line in lines if line.strip()]
    if not indents:
        return []
    common = min(indents)
    return [line[common:] if len(line) >= common else line for line in lines]


def _unparse(node: Optional[ast.AST]) -> Optional[str]:
    """Best-effort source text for a node, independent of the Python version."""
    if node is None:
        return None
    if hasattr(ast, "unparse"):
        try:
            return ast.unparse(node)  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover - defensive
            pass
    return None


def _annotation(node: Optional[ast.AST], fallback: str = "Any") -> str:
    """Render a type annotation as a compact string."""
    text = _unparse(node)
    if not text:
        return fallback
    return _DOTTED.sub(".", text.strip())


def _default(node: Optional[ast.AST]) -> Optional[str]:
    """Render a default value as source, or ``None`` when absent."""
    if node is None:
        return None
    return _unparse(node)


def _decorators(node: ast.AST) -> List[str]:
    """Return simple names of the decorators applied to ``node``."""
    names: List[str] = []
    for decorator in getattr(node, "decorator_list", []):
        text = _unparse(decorator) or ""
        names.append(text.split("(")[0].strip().split(".")[-1])
    return names


def _method_kind(decorators: Sequence[str]) -> str:
    """Classify a method by its decorators: ``property`` / ``static`` / ``method``."""
    if "property" in decorators:
        return "property"
    if "staticmethod" in decorators:
        return "static"
    if "classmethod" in decorators:
        return "class"
    return "method"


def _scalar_widget(type_hint: str) -> str:
    """Widget of a single type hint (no ``Optional``/``Union`` unwrapping)."""
    base = re.split(r"[\[\|,]", type_hint)[0].strip().strip("`").strip()
    base = base.split(".")[-1].lower()
    if base in ("int", "float", "bool", "str"):
        return base
    if base == "path" or base.endswith("path"):
        return "text"
    return "raw"


def _optional_inner(type_hint: str) -> str:
    """Inner type of ``Optional[X]`` / ``X | None`` / ``Union[X, None]``.

    A union of ``int`` and ``float`` collapses to ``float``; a union of different widgets stays
    untouched (it is a raw JSON field, not a number).
    """
    text = (type_hint or "").strip().strip("`")
    match = re.match(r"^(?:typing\.)?Optional\[(.+)\]$", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    parts = [part.strip() for part in text.split("|")]
    if len(parts) > 1:
        rest = [part for part in parts if part not in ("None", "NoneType")]
        if len(rest) == 1:
            return rest[0]
    match = re.match(r"^(?:typing\.)?Union\[(.+)\]$", text, re.DOTALL)
    if match:
        members = [member.strip() for member in match.group(1).split(",")]
        members = [member for member in members if member not in ("None", "NoneType")]
        widgets = {_scalar_widget(member) for member in members}
        if widgets == {"int", "float"}:
            return "float"
        if len(widgets) == 1:
            return members[0]
    return text


def guess_widget(type_hint: str) -> str:
    """Map a type annotation onto a UI/ipywidgets control kind.

    Only the *outer* type counts: ``Dict[int, Dict[str, List]]`` is a mapping, not an integer, so it
    must not be rendered as a number input. ``Optional[int]`` / ``int | None`` are numbers, not raw
    JSON fields.
    """
    return _scalar_widget(_optional_inner(type_hint))


def _argument_nodes(args: ast.arguments) -> List[Tuple[ast.arg, str, Optional[ast.AST]]]:
    """Yield ``(node, kind, default)`` for every declared argument."""
    positional = list(args.posonlyargs) + list(args.args)
    padding: List[Optional[ast.AST]] = [None] * (len(positional) - len(args.defaults))
    defaults: List[Optional[ast.AST]] = padding + list(args.defaults)

    collected: List[Tuple[ast.arg, str, Optional[ast.AST]]] = []
    for node, default in zip(positional, defaults):
        collected.append((node, "positional", default))
    if args.vararg is not None:
        collected.append((args.vararg, "var_positional", None))
    for node, default in zip(args.kwonlyargs, args.kw_defaults):
        collected.append((node, "keyword_only", default))
    if args.kwarg is not None:
        collected.append((args.kwarg, "var_keyword", None))
    return collected


def extract_parameters(
    func: ast.FunctionDef,
    descriptions: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Describe every argument of ``func`` using annotations + docstring text."""
    descriptions = descriptions or {}
    parameters: List[Dict[str, Any]] = []
    skip = {"self", "cls"}
    for node, kind, default in _argument_nodes(func.args):
        name = node.arg
        if name in skip:
            continue
        type_hint = _annotation(node.annotation)
        documented = descriptions.get(name, "")
        default_text = _default(default)
        parameters.append(
            {
                "name": name,
                "type": type_hint,
                "default": default_text,
                "required": default_text is None and kind in ("positional", "keyword_only"),
                "kind": kind,
                "positional_only": kind == "positional" and node in func.args.posonlyargs,
                "variadic": kind in ("var_positional", "var_keyword"),
                "description": documented,
                "widget": guess_widget(type_hint),
            }
        )
    return parameters


def _signature_text(func: ast.FunctionDef, name: Optional[str] = None) -> str:
    """Rebuild a compact ``name(a, b=1) -> Ret`` signature from the AST."""
    parts: List[str] = []
    keyword_only_seen = False
    positional_only: List[str] = []
    for parameter in extract_parameters(func):
        prefix = ""
        if parameter["kind"] == "keyword_only" and not keyword_only_seen:
            parts.append("*")
            keyword_only_seen = True
        if parameter["kind"] == "var_positional":
            prefix = "*"
            keyword_only_seen = True
        elif parameter["kind"] == "var_keyword":
            prefix = "**"
        text = f"{prefix}{parameter['name']}"
        if not parameter["variadic"] and parameter["type"] != "Any":
            text += f": {parameter['type']}"
        if parameter["default"] is not None:
            text += f" = {parameter['default']}"
        parts.append(text)
        if parameter["kind"] == "positional" and parameter.get("positional_only"):
            positional_only.append(parameter["name"])
    if positional_only:
        parts.insert(len(positional_only), "/")
    returns = _annotation(func.returns, fallback="")
    suffix = f" -> {returns}" if returns and returns != "None" else ""
    return f"{name or func.name}({', '.join(parts)}){suffix}"


def split_sections(docstring: str) -> Dict[str, List[str]]:
    """Split a numpydoc docstring into ``{section name: lines}``.

    The prose that introduces the docstring is stored under the ``""`` key. Sections are detected as
    ``Title`` followed by a line of dashes.
    """
    lines = dedent_lines(docstring)
    sections: Dict[str, List[str]] = {"": []}
    current = ""
    index = 0
    while index < len(lines):
        line = lines[index]
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if (
            line.strip()
            and _SECTION_UNDERLINE.match(following)
            and _SECTION_NAME.match(line.strip())
        ):
            current = line.strip()
            sections.setdefault(current, [])
            index += 2
            continue
        sections[current].append(line)
        index += 1
    return sections


def _first_paragraph(lines: Sequence[str]) -> str:
    """Return the first non-empty paragraph of ``lines`` joined by spaces."""
    paragraph: List[str] = []
    started = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if started:
                break
            continue
        started = True
        paragraph.append(stripped)
    return " ".join(paragraph)


def _join_description(lines: Sequence[str]) -> str:
    """Collapse a block of indented description lines into one paragraph."""
    return " ".join(line.strip() for line in lines if line.strip())


def _looks_like_entry(name: str) -> bool:
    """Check whether a docstring line start looks like a ``name`` entry."""
    return bool(name) and " " not in name.replace(",", "")


def parse_typed_entries(lines: Sequence[str]) -> List[Dict[str, str]]:
    """Parse ``name : type`` entries from a docstring section.

    Works for ``Parameters``, ``Attributes`` and ``Other Parameters``.  Text lines that belong to
    the previous entry become its ``description``.
    """
    entries: List[Dict[str, Any]] = []
    for raw in lines:
        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip())
        stripped = raw.strip()
        is_new_entry = not entries or indent <= entries[-1]["indent"]
        if is_new_entry and ":" in stripped:
            name, _, type_hint = stripped.partition(":")
            name = name.strip().strip("`")
            if _looks_like_entry(name):
                entries.append(
                    {"name": name, "type": type_hint.strip(), "indent": indent, "desc": []}
                )
                continue
        if entries:
            entries[-1]["desc"].append(stripped)
    return [
        {
            "name": entry["name"],
            "type": entry["type"],
            "description": _join_description(entry["desc"]),
        }
        for entry in entries
    ]


def parse_labelled_entries(lines: Sequence[str]) -> List[Dict[str, str]]:
    """Parse ``label`` + indented description blocks (used by ``Methods``)."""
    entries: List[Dict[str, Any]] = []
    for raw in lines:
        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip())
        stripped = raw.strip()
        if not entries or indent <= entries[-1]["indent"]:
            entries.append({"name": stripped, "indent": indent, "desc": []})
        else:
            entries[-1]["desc"].append(stripped)
    return [
        {"name": entry["name"], "description": _join_description(entry["desc"])}
        for entry in entries
    ]


_SAMPLE_LITERALS = {
    "int": "1",
    "float": "1.0",
    "bool": "False",
    "str": '"example"',
    "path": '"model"',
}

# Neutral, runnable placeholders for required string arguments whose names are
# conventional in machine learning.  They are presentation defaults only: the
# user is expected to edit them, and anything unknown falls back to "example".
STRING_PLACEHOLDERS = {
    "activation": "relu",
    "classifier_activation": "softmax",
    "hidden_activation": "relu",
    "output_activation": "linear",
    "optimizer": "adam",
    "loss": "mse",
    "metric": "accuracy",
    "voting_method": "soft",
    "method": "soft",
    "mode": "train",
    "name": "example",
    "filename": "model",
    "path": "model",
    "device": "cpu",
}


@lru_cache(maxsize=None)
def _source_lines_cached(path: str, mtime_ns: int) -> Tuple[str, ...]:
    """Read a source file once and cache its lines, keyed by mtime."""
    with open(path, "r", encoding="utf-8") as handle:
        return tuple(handle.read().splitlines(keepends=True))


def _source_lines(path: str) -> Tuple[str, ...]:
    """Source lines of ``path``; edited files are re-read, never served stale."""
    try:
        mtime_ns = os.stat(path).st_mtime_ns
    except OSError:
        mtime_ns = 0
    return _source_lines_cached(path, mtime_ns)


@lru_cache(maxsize=1024)
def _parse_source(path: str) -> ast.Module:
    """Parse ``path`` and cache the tree.

    Both the model collection and :func:`class_index` parse the same package
    files on every rebuild; sharing one cache keeps the work proportional to
    the number of edited files instead of the size of the package.
    """
    with open(path, "r", encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


def _node_source(path: Path, node: ast.AST) -> str:
    """Return the exact source text that produced ``node``."""
    lines = _source_lines(str(path))
    start = getattr(node, "lineno", 1) - 1
    end = getattr(node, "end_lineno", None) or len(lines)
    return "".join(lines[start:end]).rstrip("\n")


def _callable_records(cls: ast.ClassDef) -> List[ast.FunctionDef]:
    """Every method directly defined by ``cls``."""
    return [node for node in cls.body if isinstance(node, ast.FunctionDef)]


def _public_methods(cls: ast.ClassDef) -> List[ast.FunctionDef]:
    """Methods that are part of the public surface of ``cls``."""
    return [
        method
        for method in _callable_records(cls)
        if not method.name.startswith("_") and method.name != "__init__"
    ]


def _init_function(cls: ast.ClassDef) -> Optional[ast.FunctionDef]:
    """Return the ``__init__`` of ``cls`` when it declares one."""
    for method in _callable_records(cls):
        if method.name == "__init__":
            return method
    return None


def _documented_methods(docstring: str) -> List[Dict[str, str]]:
    """Return method entries listed in the ``Methods`` section of ``docstring``."""
    sections = split_sections(docstring or "")
    lines = sections.get("Methods") or sections.get("Public Methods") or []
    return parse_labelled_entries(lines)


def _method_index(cls: ast.ClassDef, docstring: str) -> List[Dict[str, Any]]:
    """Merge the real methods of ``cls`` with what its docstring documents."""
    documented = {
        entry["name"].split("(")[0].strip(): entry["description"]
        for entry in _documented_methods(docstring)
    }
    methods: List[Dict[str, Any]] = []
    for func in _public_methods(cls):
        description = documented.pop(func.name, "")
        if not description:
            own = split_sections(ast.get_docstring(func) or "")
            description = _first_paragraph(own.get("", []))
        decorators = _decorators(func)
        methods.append(
            {
                "name": func.name,
                "signature": _signature_text(func),
                "description": description,
                "parameters": extract_parameters(func),
                "kind": _method_kind(decorators),
                "decorators": decorators,
                "inherited": False,
            }
        )
    # Methods that only exist in the documentation (inherited from a parent).
    for name, description in documented.items():
        methods.append(
            {
                "name": name.split("(")[0].strip(),
                "signature": name,
                "description": description,
                "parameters": [],
                "kind": "method",
                "decorators": [],
                "inherited": True,
            }
        )
    return methods


_CONTAINER_SAMPLES: Tuple[Tuple[str, str], ...] = (
    ("ndarray", "np.array([])"),
    ("array", "np.array([])"),
    ("dataframe", "pd.DataFrame()"),
    ("series", "pd.Series(dtype=float)"),
    ("dict", "{}"),
    ("mapping", "{}"),
    ("list", "[]"),
    ("tuple", "()"),
    ("set", "set()"),
)


def _sample_expression(parameter: Dict[str, Any]) -> str:
    """Create a syntactically valid placeholder value for ``parameter``."""
    type_hint = parameter["type"]
    widget = guess_widget(type_hint)
    if widget in ("str", "text"):
        name = parameter["name"].lower().strip("_")
        value = STRING_PLACEHOLDERS.get(name)
        if value is None and name.endswith("_path"):
            value = "model"
        return repr(value or "example")
    if widget in _SAMPLE_LITERALS:
        return _SAMPLE_LITERALS[widget]
    lowered = type_hint.lower()
    for hint, literal in _CONTAINER_SAMPLES:
        if hint in lowered:
            return literal
    return "None"


def _parameter_name(name: str) -> str:
    """Sanitise a parameter name so it can be used as a Python identifier."""
    cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", name)
    return f"p_{cleaned}" if cleaned[:1].isdigit() else (cleaned or "parameter")


_SIDE_EFFECT_METHODS = ("save", "load", "plot", "write", "download", "delete", "reset", "remove")

#: Method names that deserialize a model from disk.  ``load_predict`` or
#: ``load_config`` are deliberately excluded: they do not return a model.
_LOADER_NAMES = frozenset({"load", "load_model", "load_from", "load_from_path"})
_LOADER_PREFIXES = ("load_from", "from_file", "from_path")
_LOAD_PATH_NAMES = ("path", "filepath", "filename", "file", "directory", "folder", "location")


def _is_literal(value: str) -> bool:
    """Check whether ``value`` is a scalar literal that can be inlined in a call."""
    if value in ("True", "False", "None"):
        return True
    if value.startswith(('"', "'")):
        return True
    try:
        float(value)
    except ValueError:
        return False
    return True


def _call_safe_methods(model: Dict[str, Any], limit: int = 2) -> List[str]:
    """Public methods that can be called without arguments and without side effects."""
    calls: List[str] = []
    for method in model["methods"]:
        if method["kind"] == "property":
            continue  # accessed as an attribute, never called
        if method["inherited"] and not method["parameters"]:
            continue  # documented only: the signature is unknown
        if any(parameter["required"] for parameter in method["parameters"]):
            continue
        if any(token in method["name"].lower() for token in _SIDE_EFFECT_METHODS):
            continue
        calls.append(f"model.{method['name']}()")
        if len(calls) >= limit:
            break
    return calls


def _is_loader_name(name: str) -> bool:
    """Check whether ``name`` is the public name of a model loader."""
    lowered = (name or "").lower()
    return lowered in _LOADER_NAMES or lowered.startswith(_LOADER_PREFIXES)


def _load_path_parameter(method: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the parameter of ``method`` that receives the model path.

    Model loaders are written by hand and their first argument is not always
    called ``path`` (``name``, ``filename`` or ``filepath`` are common), so the
    name and the annotation are both considered.  ``*args``/``**kwargs`` cannot
    be filled from JSON and are ignored.
    """
    fallback: Optional[Dict[str, Any]] = None
    for parameter in method.get("parameters") or []:
        if parameter.get("variadic"):
            continue
        if parameter.get("kind") not in ("positional", "keyword_only"):
            continue
        name = str(parameter.get("name") or "").lower()
        type_hint = str(parameter.get("type") or "").lower()
        if any(token in name for token in _LOAD_PATH_NAMES) or "path" in type_hint:
            return parameter
        if fallback is None and (name == "name" or type_hint in ("str", "path")):
            fallback = parameter
    return fallback


def _loader_default(parameter: Optional[Dict[str, Any]]) -> Optional[str]:
    """Literal default path recorded by the catalog, when it is a string."""
    if not parameter:
        return None
    text = parameter.get("default")
    if not text:
        return None
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError):
        return None
    return value if isinstance(value, str) else None


def _model_loaders(model: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Describe the methods that can load a saved model from a path.

    A static/class loader (``HMM.load_model``) rebuilds the instance on its own;
    an instance loader (``Arima.load_model``) needs a constructor first.  Both
    cases are returned so the HTTP layer can decide whether constructor
    arguments are required.
    """
    loaders: List[Dict[str, Any]] = []
    for method in model.get("methods") or []:
        name = method.get("name") or ""
        if not _is_loader_name(name):
            continue
        if method.get("kind") == "property":
            continue
        if method.get("inherited") and not method.get("parameters"):
            continue
        path_parameter = _load_path_parameter(method)
        if path_parameter is None:
            continue
        loaders.append(
            {
                "name": name,
                "signature": method.get("signature") or name,
                "kind": method.get("kind") or "method",
                "description": method.get("description") or "",
                "path_parameter": path_parameter["name"],
                "path_type": path_parameter.get("type") or "str",
                "default_path": _loader_default(path_parameter),
                "requires_instance": method.get("kind") == "method",
            }
        )
    loaders.sort(
        key=lambda loader: (
            0 if loader["name"] == "load" else 1,
            loader["requires_instance"],
            loader["name"],
        )
    )
    return loaders


def _compat_loaders(model: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Loaders declared by the private implementation of ``model``.

    Some packages keep a modern implementation in ``_module.py`` and a legacy one
    in ``module.py`` (the deep models pick one at import time depending on the
    TensorFlow version).  The catalog introspects the public module, but the
    private one may be the only one with ``save``/``load``; merging its loaders
    lets the UI load a saved model without changing the public surface.
    """
    path = REPO_ROOT / str(model.get("path") or "")
    if not path.is_file():
        return []
    private = path.with_name("_" + path.name)
    if private == path or not private.is_file():
        return []
    try:
        tree = ast.parse(private.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):  # pragma: no cover - unreadable legacy module
        return []
    for node in _candidate_classes(tree):
        if node.name != model["name"]:
            continue
        methods = _method_index(node, ast.get_docstring(node) or "")
        loaders = _model_loaders({"methods": methods})
        module_name = ".".join(private.relative_to(REPO_ROOT).with_suffix("").parts)
        for loader in loaders:
            loader["module"] = module_name
        return loaders
    return []


def _example_code(model: Dict[str, Any]) -> str:
    """Generate a usage example straight from the real constructor signature."""
    required = [p for p in model["parameters"] if p["required"] and not p["variadic"]]
    optional = [p for p in model["parameters"] if not p["required"] and not p["variadic"]]

    arguments: List[str] = []
    setup: List[str] = []
    for parameter in required:
        name = _parameter_name(parameter["name"])
        expression = parameter["sample"]
        if _is_literal(expression):
            arguments.append(f"{parameter['name']}={expression}")
            continue
        setup.append(f"{name} = {expression}  # {parameter['type']}")
        arguments.append(f"{parameter['name']}={name}")

    body = "\n".join(setup)
    imports = [model["import_statement"]]
    if "np." in body:
        imports.append("import numpy as np")
    if "pd." in body:
        imports.append("import pandas as pd")

    lines = [*imports, ""]
    if setup:
        lines.extend(setup)
        lines.append("")
    lines.append(f"model = {model['name']}({', '.join(arguments)})")

    calls = model.get("safe_calls") or []
    if calls:
        lines.append("")
        lines.append("# Ejemplo de uso")
        lines.extend(f"# {call}" for call in calls)

    if optional:
        summary = ", ".join(
            f"{p['name']}={p['default']}" if p["default"] is not None else p["name"]
            for p in optional
        )
        lines.append("")
        lines.append(f"# Opcionales: {summary}")
    return "\n".join(lines).strip() + "\n"


def _plural(count: int, singular: str, plural: str) -> str:
    """``_plural(1, "método", "métodos")`` -> ``"1 método"``."""
    return f"{count} {singular if count == 1 else plural}"


def _tags(model: Dict[str, Any]) -> List[str]:
    """Derive search tags from the category, the name and the class hierarchy."""
    tags: List[str] = [model["category_label"]]
    for word in split_identifier(model["name"]).split():
        if len(word) > 2 and word.lower() not in {tag.lower() for tag in tags}:
            tags.append(word)
    for base in model.get("bases", []):
        if base not in tags:
            tags.append(base)
    if model["methods"]:
        tags.append(_plural(len(model["methods"]), "método", "métodos"))
    if model["parameters"]:
        tags.append(_plural(len(model["parameters"]), "parámetro", "parámetros"))
    return tags


def _to_model(record: Dict[str, Any]) -> Dict[str, Any]:
    """Turn an AST record into the public catalog entry.

    Every key of the returned mapping is ``snake_case``: the JSON projections of the web API mirror
    the catalog verbatim, so a single naming convention keeps the payloads consistent with the
    ``offset``/``limit`` query parameters.
    """
    model = dict(record)
    label, icon = category_meta(model["category"])
    model["category_label"] = label
    model["icon"] = icon
    # ``id`` is the catalog type/architecture.  Deployed instances get their own
    # unique ``model_id``; ``model_type_id`` makes the distinction explicit.
    model["model_type_id"] = model["id"]
    model["short_description"] = _first_paragraph(split_sections(model["docstring"]).get("", []))
    model["full_description"] = model["docstring"].strip() or model["short_description"]
    model["title"] = split_identifier(model["name"])
    model["import_statement"] = f"from {model['module']} import {model['name']}"
    model["parameters"] = [
        {**parameter, "sample": _sample_expression(parameter)} for parameter in model["parameters"]
    ]
    model["safe_calls"] = _call_safe_methods(model)
    model["example"] = _example_code(model)
    model["loaders"] = _model_loaders(model) or _compat_loaders(model)
    model["tags"] = _tags(model)
    model["line_count"] = model["source"].count("\n") + 1
    # Precomputed once per catalog build so every search request scans a plain
    # string instead of re-serialising every model field.  The web API pops it
    # before serialising (:func:`server_core.model_payload`).
    model["_haystack"] = _haystack(model)
    for private in ("_node", "docstring"):
        model.pop(private, None)
    return model


def _category_of(module_path: Path, package_dir: Path) -> str:
    """Category name for ``module_path`` derived purely from the layout."""
    relative = module_path.relative_to(package_dir)
    parts = relative.parts
    if len(parts) == 1:
        return module_path.stem if module_path.stem != "__init__" else ""
    # Inside a sub-package: use the sub-package directory name.
    return parts[0]


def _module_name(module_path: Path, package_dir: Path, package: str) -> str:
    """Dotted import path of ``module_path`` (``likelihood.models.deep.gan``)."""
    relative = module_path.relative_to(package_dir).with_suffix("")
    parts = [part for part in relative.parts if part != "__init__"]
    return ".".join([package, *parts])


def _candidate_classes(tree: ast.Module) -> List[ast.ClassDef]:
    """Public, top-level classes defined by ``tree``.

    Helper *functions* are deliberately ignored: the catalog describes the models of the library,
    and those are always classes (loss functions, sampling helpers, callbacks, ... are
    implementation details).
    """
    return [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
    ]


def _base_class_names(cls: ast.ClassDef) -> List[str]:
    """Return simple names of the classes ``cls`` inherits from."""
    names: List[str] = []
    for base in cls.bases:
        text = _unparse(base) or ""
        if text:
            names.append(text.split("[")[0].split(".")[-1].strip())
    return names


def _init_arguments(cls: ast.ClassDef) -> List[ast.arg]:
    """Argument nodes of the ``__init__`` of ``cls``."""
    init = _init_function(cls)
    return [] if init is None else [arg for arg, _, _ in _argument_nodes(init.args)]


def _collect_module(
    module_path: Path,
    package_dir: Path,
    package: str,
    include_private: bool,
    min_parameters: int,
) -> List[Dict[str, Any]]:
    """Extract every model record defined in a single module."""
    tree = _parse_source(str(module_path))
    category = _category_of(module_path, package_dir)
    module_name = _module_name(module_path, package_dir, package)
    if category == "utils" and not include_private:
        return []

    models: List[Dict[str, Any]] = []
    for node in _candidate_classes(tree):
        if len(_init_arguments(node)) < min_parameters:
            continue
        docstring = ast.get_docstring(node) or ""
        if not docstring and not include_private:
            continue
        sections = split_sections(docstring)
        documented = _documented_parameters(docstring)
        documented.update(
            {
                entry["name"].strip("`"): entry["description"]
                for entry in parse_typed_entries(sections.get("Attributes", []))
            }
        )
        initialiser = _init_function(node)
        assert initialiser is not None
        parameters = extract_parameters(initialiser, documented)
        if any(p["kind"] == "var_keyword" for p in parameters):
            # The class forwards **kwargs, so the documented keyword arguments
            # really can be passed to the constructor.
            parameters.extend(
                _keyword_parameters(docstring, {parameter["name"] for parameter in parameters})
            )
        parameters = [p for p in parameters if p["kind"] != "var_keyword"]
        models.append(
            {
                "id": node.name,
                "name": node.name,
                "kind": "class",
                "category": category,
                "module": module_name,
                "path": str(module_path.relative_to(package_dir.parent.parent)),
                "lineno": getattr(node, "lineno", 0),
                "docstring": docstring,
                "signature": _signature_text(initialiser, name=node.name),
                "parameters": parameters,
                "attributes": parse_typed_entries(sections.get("Attributes", [])),
                "methods": _method_index(node, docstring),
                "source": _node_source(module_path, node),
                "bases": _base_class_names(node),
                "_node": node,
            }
        )
    return models


def iter_modules(package_dir: Path) -> List[Path]:
    """All candidate modules, sorted, skipping private and cache files."""
    modules: List[Path] = []
    for path in sorted(package_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        if path.name.startswith("_"):
            continue
        modules.append(path)
    return modules


def _public_module_first(path: Path) -> Tuple[int, str]:
    """Sort key that prefers public modules over private ones."""
    return (1 if path.name.startswith("_") else 0, str(path))


def class_index(package_dir: Path) -> Dict[str, ast.ClassDef]:
    """Map every class defined in the surrounding package to its AST node.

    Base classes are resolved through this index so that a model inherits the methods and parameter
    documentation implemented by its parents (``Arima`` -> ``AbstractArima``, ``SimulationEngine``
    -> ``FeatureSelection``).
    """
    index: Dict[str, ast.ClassDef] = {}
    root = package_dir.parent
    for path in sorted(root.rglob("*.py"), key=_public_module_first):
        if "__pycache__" in path.parts:
            continue
        try:
            tree = _parse_source(str(path))
        except (SyntaxError, UnicodeDecodeError):  # pragma: no cover - defensive
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name not in index:
                index[node.name] = node
    return index


def base_chain(
    cls: ast.ClassDef, index: Dict[str, ast.ClassDef], limit: int = 10
) -> List[ast.ClassDef]:
    """Return resolvable ancestors of ``cls``, nearest first."""
    chain: List[ast.ClassDef] = []
    seen = {cls.name}
    queue = list(_base_class_names(cls))
    while queue and len(chain) < limit:
        name = queue.pop(0)
        if name in seen:
            continue
        seen.add(name)
        parent = index.get(name)
        if parent is None:
            continue
        chain.append(parent)
        queue.extend(_base_class_names(parent))
    return chain


def _documented_parameters(docstring: str) -> Dict[str, str]:
    """``{parameter: description}`` taken from every parameter-like section."""
    sections = split_sections(docstring)
    documented: Dict[str, str] = {}
    for section_name in ("Parameters", "Keyword Arguments", "Other Parameters"):
        for entry in parse_typed_entries(sections.get(section_name, [])):
            documented.setdefault(entry["name"].strip("`"), entry["description"])
    return documented


_DEFAULT_IN_TEXT = re.compile(r"[Dd]efaults?\s*(?:is|to|:|=)?\s*`?([^`.,;)\n]+)`?")


def _keyword_parameters(docstring: str, known: set) -> List[Dict[str, Any]]:
    """Recover the keyword arguments a constructor accepts through ``**kwargs``.

    Many models forward optional settings through ``**kwargs`` and document them in a ``Keyword
    Arguments`` section.  Those entries are real, user facing parameters, so they are surfaced
    alongside the declared signature.
    """
    sections = split_sections(docstring)
    entries: List[Dict[str, str]] = []
    for section_name in ("Keyword Arguments", "Other Parameters"):
        entries.extend(parse_typed_entries(sections.get(section_name, [])))

    parameters: List[Dict[str, Any]] = []
    for entry in entries:
        name = entry["name"].strip("`")
        if not name or name in known or name in ("kwargs", "args", "self"):
            continue
        match = _DEFAULT_IN_TEXT.search(entry["description"])
        default = match.group(1).strip() if match else None
        type_hint = entry["type"].strip().strip("`") or "Any"
        parameters.append(
            {
                "name": name,
                "type": type_hint,
                "default": default,
                "required": False,
                "kind": "keyword_only",
                "variadic": False,
                "description": entry["description"],
                "widget": guess_widget(type_hint),
            }
        )
    return parameters


def _merge_inherited(records: Sequence[Dict[str, Any]], index: Dict[str, ast.ClassDef]) -> None:
    """Add the public methods and parameter docs a model inherits from its parents."""
    for record in records:
        own_methods = {method["name"] for method in record["methods"]}
        for ancestor in base_chain(record["_node"], index):
            docstring = ast.get_docstring(ancestor) or ""
            if record.get("inheritedFrom") is None:
                record["inheritedFrom"] = ancestor.name
            for method in _method_index(ancestor, docstring):
                if method["name"] in own_methods:
                    continue
                method["inherited"] = True
                record["methods"].append(method)
                own_methods.add(method["name"])
            described = _documented_parameters(docstring)
            for parameter in record["parameters"]:
                if not parameter["description"]:
                    parameter["description"] = described.get(parameter["name"], "")


def build_catalog(
    package_dir: Optional[Path] = None,
    min_parameters: int = 0,
    include_private: bool = False,
) -> List[Dict[str, Any]]:
    """Introspect the package and return the list of models.

    Parameters
    ----------
    package_dir :
        Directory holding the model modules.  Defaults to
        ``likelihood/models`` next to this file.
    min_parameters :
        Minimum number of constructor arguments a class must declare to be
        considered a model.  ``0`` keeps every documented class.
    include_private :
        Also include undocumented classes and abstract base classes.

    Returns
    -------
    list of dict
        One entry per model, sorted by category and then by title.

    Notes
    -----
    A public class that serves as a base for another discovered class is
    treated as an abstract implementation detail and skipped (for example
    ``AbstractArima``, whose subclasses ``Arima`` and ``FourierRegression``
    are the actual models).
    """
    package_dir = Path(package_dir or DEFAULT_PACKAGE_DIR)
    if not package_dir.is_dir():
        raise FileNotFoundError(f"Model package directory not found: {package_dir}")
    package = _package_name(package_dir)

    records: List[Dict[str, Any]] = []
    for module_path in iter_modules(package_dir):
        records.extend(
            _collect_module(module_path, package_dir, package, include_private, min_parameters)
        )

    _merge_inherited(records, class_index(package_dir))

    if not include_private:
        base_names = {base for record in records for base in record.get("bases", [])}
        records = [record for record in records if record["id"] not in base_names]

    catalog = [_to_model(record) for record in records]
    catalog.sort(key=lambda item: (item["category"], item["title"].lower()))
    return catalog


def _package_name(package_dir: Path) -> str:
    """Reconstruct the dotted package name from an on-disk directory."""
    parts: List[str] = []
    current = package_dir
    while (current / "__init__.py").exists():
        parts.append(current.name)
        current = current.parent
    return ".".join(reversed(parts)) or package_dir.name


def models_by_category(catalog: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group ``catalog`` into ``{category: [models]}``."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for model in catalog:
        grouped.setdefault(model["category"], []).append(model)
    return grouped


def category_index(catalog: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Lightweight category descriptors used by the web UI."""
    grouped = models_by_category(catalog)
    index: List[Dict[str, Any]] = []
    for name in sorted(grouped):
        label, icon = category_meta(name)
        index.append({"id": name, "label": label, "icon": icon, "count": len(grouped[name])})
    return index


def find_model(catalog: Sequence[Dict[str, Any]], model_id: str) -> Optional[Dict[str, Any]]:
    """Look a model up by id, tolerating case differences."""
    for model in catalog:
        if model["id"] == model_id:
            return model
    lowered = model_id.lower()
    for model in catalog:
        if model["id"].lower() == lowered:
            return model
    return None


def filter_by_category(catalog: Sequence[Dict[str, Any]], category: str) -> List[Dict[str, Any]]:
    """Models belonging to ``category`` (case insensitive)."""
    lowered = category.strip().lower()
    return [model for model in catalog if model["category"].lower() == lowered]


def _haystack(model: Dict[str, Any]) -> str:
    """Every searchable text of ``model`` joined into a single string."""
    cached = model.get("_haystack")
    if cached:
        return str(cached)
    parts = [
        model["id"],
        model["title"],
        model["category"],
        model["category_label"],
        model["module"],
        model["short_description"],
        model["full_description"],
        " ".join(model["tags"]),
        " ".join(method["name"] for method in model["methods"]),
        " ".join(parameter["name"] for parameter in model["parameters"]),
    ]
    return " ".join(parts).lower()


def normalize_tags(tags: Sequence[str] | str | None) -> List[str]:
    """Split a tag filter into a list of lower case, non empty tags.

    Tags are separated by commas because a single tag may contain spaces (``Deep Learning``).  Both
    ``"a,b"`` and ``["a", "b"]`` are accepted, which lets the HTTP layer pass either repeated query
    parameters or one comma separated value.
    """
    if tags is None:
        return []
    values = [tags] if isinstance(tags, str) else [str(value) for value in tags]
    normalized: List[str] = []
    for value in values:
        for chunk in value.split(","):
            tag = chunk.strip().lower()
            if tag and tag not in normalized:
                normalized.append(tag)
    return normalized


def filter_by_tags(
    catalog: Sequence[Dict[str, Any]], tags: Sequence[str] | str | None
) -> List[Dict[str, Any]]:
    """Models carrying *every* tag of ``tags`` (case insensitive)."""
    wanted = normalize_tags(tags)
    if not wanted:
        return list(catalog)
    selected: List[Dict[str, Any]] = []
    for model in catalog:
        available = {tag.lower() for tag in model["tags"]}
        if all(tag in available for tag in wanted):
            selected.append(model)
    return selected


def search_models(
    catalog: Sequence[Dict[str, Any]],
    query: str,
    tags: Sequence[str] | str | None = None,
) -> List[Dict[str, Any]]:
    """Free text search across names, descriptions, tags, methods and parameters.

    ``tags`` optionally narrows the result down to the models that declare all of the given tags.
    """
    needle = query.strip().lower()
    wanted = normalize_tags(tags)
    if not needle:
        return filter_by_tags(catalog, wanted)
    terms = [term for term in re.split(r"\s+", needle) if term]
    matches = []
    for model in catalog:
        haystack = _haystack(model)
        if all(term in haystack for term in terms):
            matches.append(model)
    return filter_by_tags(matches, wanted)


def related_models(
    catalog: Sequence[Dict[str, Any]], model: Dict[str, Any], limit: int = 5
) -> List[Dict[str, Any]]:
    """Models that share tags or category with ``model``, best match first.

    The score is ``2 * shared tags + 1 * same category``, so a model of another
    category with two tags in common ranks above a sibling of the same
    category.  Only models with a positive score are returned, and the result
    is empty when the model declares neither tags nor a populated category.

    Returns
    -------
    list of dict
        ``[{"model": ..., "score": ..., "shared_tags": [...]}, ...]``.
    """
    own_tags = {tag.lower(): tag for tag in model["tags"]}
    ranked: List[Tuple[int, List[str], Dict[str, Any]]] = []
    for candidate in catalog:
        if candidate["id"] == model["id"]:
            continue
        candidate_tags = {tag.lower() for tag in candidate["tags"]}
        shared = [tag for key, tag in own_tags.items() if key in candidate_tags]
        score = 2 * len(shared)
        if candidate["category"] == model["category"]:
            score += 1
        if score <= 0:
            continue
        ranked.append((score, shared, candidate))
    ranked.sort(key=lambda item: (-item[0], item[2]["title"].lower()))
    if limit > 0:
        ranked = ranked[:limit]
    return [
        {"model": candidate, "score": score, "shared_tags": shared}
        for score, shared, candidate in ranked
    ]


def facet_counts(catalog: Sequence[Dict[str, Any]], top: int = 25) -> Dict[str, Any]:
    """Category and tag counters used by the faceted search.

    Parameters
    ----------
    catalog:
        Models the facets are computed on (the caller decides whether the tag
        filter is applied before or after).
    top:
        Maximum number of tags returned, most frequent first.

    Returns
    -------
    dict
        ``{"categories": [...], "tags": [{"tag": ..., "count": ...}, ...]}``.
    """
    category_counts: Dict[str, int] = {}
    tag_counts: Dict[str, int] = {}
    labels: Dict[str, str] = {}
    for model in catalog:
        category = model["category"]
        category_counts[category] = category_counts.get(category, 0) + 1
        labels[category] = model["category_label"]
        for tag in {tag: None for tag in model["tags"]}:  # unique, keeps order
            key = tag.lower()
            tag_counts[key] = tag_counts.get(key, 0) + 1
    categories = [
        {
            "id": name,
            "label": labels.get(name, name),
            "icon": category_meta(name)[1],
            "count": count,
        }
        for name, count in sorted(category_counts.items())
    ]
    tags = [
        {"tag": name, "count": count}
        for name, count in sorted(tag_counts.items(), key=lambda item: (-item[1], item[0]))[:top]
    ]
    return {"categories": categories, "tags": tags}


def summarize(catalog: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """``{category: count}`` plus a ``total`` entry."""
    summary = {name: len(items) for name, items in models_by_category(catalog).items()}
    summary["total"] = len(catalog)
    return summary


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Introspect the likelihood model catalog")
    parser.add_argument("--package-dir", type=Path, default=DEFAULT_PACKAGE_DIR)
    parser.add_argument("--all", action="store_true", help="include undocumented definitions")
    parser.add_argument("--json", action="store_true", help="dump the full catalog as JSON")
    parser.add_argument("--list", action="store_true", help="print a human readable summary")
    arguments = parser.parse_args(argv)

    catalog = build_catalog(arguments.package_dir, include_private=arguments.all)
    if arguments.json:
        print(json.dumps(catalog, indent=2, ensure_ascii=False))
        return 0

    for category, count in sorted(summarize(catalog).items()):
        if category == "total":
            print(f"{count:>4}  TOTAL")
        else:
            label, icon = category_meta(category)
            print(f"{count:>4}  {icon} {label} ({category})")
    if arguments.list:
        print()
        for model in catalog:
            print(f"  {model['icon']} {model['id']:<24} {model['module']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
