#!/usr/bin/env python
"""Which directory ``init_adapter_from`` reads: the checkpoint root, or a merged checkpoint's marked
``resume_adapter/``; a missing directory or one without an adapter file is refused."""

import pytest
import torch

from halo.checkpoint.adapters import warm_start_adapter_dir, write_adapter_file
from halo.checkpoint.format import RESUME_ADAPTER_DIR, RESUME_ADAPTER_MARKER_FILE


def test_adapter_dir_is_the_root_or_the_marked_resume_adapter(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    write_adapter_file({"w": torch.zeros(1)}, str(plain))
    assert warm_start_adapter_dir(str(plain)) == str(plain)

    merged = tmp_path / "merged"
    (merged / RESUME_ADAPTER_DIR).mkdir(parents=True)
    write_adapter_file({"w": torch.zeros(1)}, str(merged / RESUME_ADAPTER_DIR))
    (merged / RESUME_ADAPTER_MARKER_FILE).touch()
    assert warm_start_adapter_dir(str(merged)) == str(merged / RESUME_ADAPTER_DIR)


def test_a_missing_directory_is_refused(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        warm_start_adapter_dir(str(tmp_path / "checkpoint-20"))


def test_a_directory_without_an_adapter_file_is_refused(tmp_path):
    (tmp_path / "model.safetensors").touch()
    with pytest.raises(ValueError, match="holds no adapter weight file"):
        warm_start_adapter_dir(str(tmp_path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
