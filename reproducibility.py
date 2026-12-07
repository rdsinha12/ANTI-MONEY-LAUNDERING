"""Reproducibility utilities: hashing, fingerprints, atomic checkpoints, logging.

Every cached artifact is written atomically (temp file + ``os.replace``) and is
accompanied by a ``fingerprint`` derived from the configuration subset that
determines its content, the dataset hash, and its fold identity.  An artifact
is reused only if its stored fingerprint equals the fingerprint recomputed for
the current run; otherwise it is recomputed (proposal section 7.1, 7.3, 7.5).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import pandas as pd

from aml_pipeline import ARTIFACT_SCHEMA_VERSION, __version__

LOGGER_NAME = "aml_pipeline"

#: Third-party distributions whose versions are recorded in every run manifest.
TRACKED_PACKAGES = (
    "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "imbalanced-learn",
    "networkx", "numba", "xgboost", "lightgbm", "catboost", "shap", "lime",
    "matplotlib", "seaborn", "PyYAML", "psutil",
)


def get_logger(name: str | None = None) -> logging.Logger:
    """Return the package logger or one of its children."""
    return logging.getLogger(LOGGER_NAME if not name else f"{LOGGER_NAME}.{name}")


class _JsonLineFormatter(logging.Formatter):
    """Format log records as one JSON object per line (machine-readable log)."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "data", None)
        if extra is not None:
            payload["data"] = to_jsonable(extra)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(logs_dir: Path, profile: str, command: str, level: int = logging.INFO) -> Path:
    """Configure console, text-file and JSON-lines logging for one CLI invocation."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = logs_dir / f"{profile}_{command}_{stamp}"
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    text_format = logging.Formatter(f"%(asctime)s [{profile}] %(levelname)s %(name)s: %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(text_format)
    file_handler = logging.FileHandler(base.with_suffix(".log"), encoding="utf-8")
    file_handler.setFormatter(text_format)
    json_handler = logging.FileHandler(base.with_suffix(".jsonl"), encoding="utf-8")
    json_handler.setFormatter(_JsonLineFormatter())
    for handler in (console, file_handler, json_handler):
        logger.addHandler(handler)
    logger.propagate = False
    return base.with_suffix(".log")


# --------------------------------------------------------------------------- hashing

def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas / path objects into JSON-serialisable types."""
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def stable_hash(*parts: Any) -> str:
    """SHA-256 over a canonical JSON encoding of ``parts`` (order-insensitive for dict keys)."""
    blob = json.dumps(to_jsonable(parts), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def fingerprint(kind: str, dataset_hash: str, identity: Mapping[str, Any], settings: Any) -> str:
    """Fingerprint of a cached artifact.

    Parameters
    ----------
    kind: artifact type, e.g. ``"graph_features"`` or ``"unit"``.
    dataset_hash: combined SHA-256 of the raw dataset files.
    identity: fold / scope / configuration-cell identity of the artifact.
    settings: configuration subset that determines the artifact's content.
    """
    return stable_hash(kind, ARTIFACT_SCHEMA_VERSION, dataset_hash, identity, settings)


def array_digest(array: np.ndarray) -> str:
    """Short SHA-256 digest of an array's bytes (used to pin row-identity of folds)."""
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()[:16]


# --------------------------------------------------------------------------- atomic IO

def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")


def _replace(tmp: Path, path: Path) -> None:
    """``os.replace`` with a few retries (Windows can transiently lock files)."""
    last_error: Exception | None = None
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:  # pragma: no cover - depends on OS scheduling
            last_error = exc
            time.sleep(0.25 * (attempt + 1))
    raise last_error  # type: ignore[misc]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    _replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(to_jsonable(payload), indent=2, sort_keys=False, ensure_ascii=False))


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    frame.to_parquet(tmp, index=False)
    _replace(tmp, path)


def atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    frame.to_csv(tmp, index=False)
    _replace(tmp, path)


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    with open(tmp, "wb") as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    _replace(tmp, path)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_if_valid(meta_path: Path, expected_fingerprint: str, required_files: tuple[Path, ...] = ()) -> dict | None:
    """Return artifact metadata iff it exists, is complete and matches the fingerprint.

    The metadata JSON is always written *after* the payload files, so its
    presence with ``status == "complete"`` certifies that the artifact was
    fully written.  Any mismatch returns ``None`` and the caller recomputes.
    """
    if not meta_path.exists():
        return None
    try:
        meta = read_json(meta_path)
    except (OSError, json.JSONDecodeError):
        return None
    if meta.get("status") != "complete" or meta.get("fingerprint") != expected_fingerprint:
        return None
    if any(not f.exists() for f in required_files):
        return None
    return meta


# --------------------------------------------------------------------------- environment

def package_versions() -> dict[str, str | None]:
    """Installed versions of the tracked third-party packages."""
    from importlib import metadata

    versions: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def environment_snapshot() -> dict[str, Any]:
    """Describe the software/hardware environment for the run manifest."""
    import psutil

    memory = psutil.virtual_memory()
    return {
        "aml_pipeline_version": __version__,
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(memory.total / 1024**3, 2),
        "ram_available_gb": round(memory.available / 1024**3, 2),
        "packages": package_versions(),
        "captured_at": utc_now(),
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def keep_system_awake(enabled: bool = True) -> Iterator[bool]:
    """Ask Windows not to enter sleep while the block runs (no system setting is changed).

    Uses ``SetThreadExecutionState``; the request ends automatically when the
    block exits or the process stops. Closing the laptop lid can still trigger
    sleep, depending on the power settings. On other platforms this does nothing.
    """
    if not enabled or sys.platform != "win32":
        yield False
        return
    import ctypes

    es_continuous, es_system_required = 0x80000000, 0x00000001
    kernel32 = ctypes.windll.kernel32
    active = bool(kernel32.SetThreadExecutionState(es_continuous | es_system_required))
    try:
        yield active
    finally:
        kernel32.SetThreadExecutionState(es_continuous)


def derive_seed(base_seed: int, *components: Any) -> int:
    """Deterministically derive a 31-bit seed from a base seed and labelled components.

    Used wherever several independent random streams are needed from one
    documented seed (e.g. one resampling seed per inner fold).
    """
    digest = hashlib.sha256(json.dumps([int(base_seed), to_jsonable(components)]).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
