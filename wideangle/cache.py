"""Fingerprint engine outputs against the source datasets used to create them."""
from __future__ import annotations

import json
from pathlib import Path


def engine_cache_manifest(input_csv: Path, reference_csv: Path | None = None) -> dict:
    files = {}
    for name, path in (("input", input_csv), ("reference", reference_csv)):
        if path is None:
            files[name] = None
            continue
        resolved = Path(path).resolve()
        stat = resolved.stat()
        files[name] = {
            "path": str(resolved),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return {"files": files}


def cache_manifest_matches(
    manifest_path: Path,
    input_csv: Path,
    reference_csv: Path | None = None,
) -> bool:
    try:
        stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except json.JSONDecodeError:
        return False
    return stored == engine_cache_manifest(input_csv, reference_csv)


def write_cache_manifest(
    manifest_path: Path,
    input_csv: Path,
    reference_csv: Path | None = None,
) -> None:
    manifest_path.write_text(
        json.dumps(engine_cache_manifest(input_csv, reference_csv), indent=2),
        encoding="utf-8",
    )
