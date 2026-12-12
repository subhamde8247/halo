"""SFT's ``init_adapter_from``: unset by default, a blank path refused when the arguments are built rather than after
the model load."""

import pytest

from halo.configs.sft import SFTScriptArguments


def test_unset_by_default():
    assert SFTScriptArguments().init_adapter_from is None


def test_a_path_is_kept():
    assert SFTScriptArguments(init_adapter_from="/runs/r/checkpoints/checkpoint-150").init_adapter_from.endswith(
        "checkpoint-150"
    )


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_path_is_refused(blank):
    with pytest.raises(ValueError, match="init_adapter_from must be a non-blank string"):
        SFTScriptArguments(init_adapter_from=blank)
