"""Guarded JSON metadata and Parquet observations."""
import hashlib
import io
import json
import os
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

from ..paths import owned_output_path


class CacheValidationError(ValueError):
    """A cache exists but cannot be trusted for this request."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_timestamp(value: str) -> None:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("Retrieval timestamps must include a timezone.")


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, default=_encode).encode("utf-8")


def _encode(value: object) -> str:
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError("Unsupported JSON value.")


def fingerprint(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def read_json(relative_path: str | Path):
    path = _write_path(relative_path, ".json", {"datasets", "cache", "artifacts"})
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(relative_path: str | Path, value: object) -> None:
    _write_bytes(relative_path, canonical_json(value), ".json", {"datasets", "cache", "artifacts"})


def read_parquet(relative_path: str | Path, checksum: str):
    import pyarrow.parquet as pq

    payload = _write_path(relative_path, ".parquet", {"datasets", "cache", "artifacts"}).read_bytes()
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError("Parquet checksum mismatch.")
    return pq.ParquetFile(io.BytesIO(payload)).read()


def write_parquet(relative_path: str | Path, table) -> str:
    import pyarrow.parquet as pq

    buffer = io.BytesIO()
    pq.write_table(table, buffer, compression="snappy")
    payload = buffer.getbuffer()
    _write_bytes(relative_path, payload, ".parquet", {"datasets", "cache", "artifacts"})
    return hashlib.sha256(payload).hexdigest()


def _write_bytes(relative_path, payload, suffix, allowed_roots):
    path = _write_path(relative_path, suffix, allowed_roots)
    path.parent.mkdir(parents=True, exist_ok=True)
    path = _write_path(relative_path, suffix, allowed_roots)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, _write_path(relative_path, suffix, allowed_roots))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_path(relative_path, suffix, allowed_roots):
    from ..paths import PROJECT_ROOT

    path = owned_output_path(relative_path)
    parts = path.relative_to(PROJECT_ROOT).parts
    if parts[0] not in allowed_roots or path.suffix != suffix:
        raise ValueError("Invalid acquisition output location or file extension.")
    return path
