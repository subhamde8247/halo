"""The live research tools' JSON disk cache, laid out as gtm_bench's ``DiskCache`` lays it out so either side reads the
other's entries, and the atomic JSON write it and the cross-process pacers share."""

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any


def save_json(path: Path, value: Any) -> None:
    """Write ``value`` to ``path`` through a uniquely named temporary file, so no reader, thread or process ever sees
    half of it."""
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


class DiskCache:
    """JSON values under ``root/<namespace>/<sha256 of key>.json``; ``root=None`` disables it."""

    def __init__(self, root: Path | None):
        self.root = root

    def _path(self, namespace: str, key: str) -> Path | None:
        if self.root is None:
            return None
        return self.root / namespace / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def get(self, namespace: str, key: str) -> Any | None:
        path = self._path(namespace, key)
        if path is None or not path.exists():
            return None
        try:
            return json.loads(path.read_text())["value"]
        except (OSError, ValueError, KeyError):
            return None

    def put(self, namespace: str, key: str, value: Any) -> None:
        path = self._path(namespace, key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        save_json(path, {"key": key, "saved_at": time.time(), "value": value})
