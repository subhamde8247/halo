"""The teacher SFT recipe trains the adapter the gtm_research GRPO main arm starts from (``init_adapter_from``), and a
warm start restores it only onto the same model, sink policy, expert-parallel width, LoRA targets, rank and scaling:
another value is refused at the restore, after a GPU job has loaded the model. The template has to match too, since
the adapter learns the rendering the rollouts use."""

import pytest
import yaml

from tests.common.repo import REPO_ROOT

SFT_RECIPE = REPO_ROOT / "examples/sft/gptoss/gptoss-20b-gtm-research-teacher-lora.yaml"
GRPO_RECIPES = [
    REPO_ROOT / "examples/grpo/environmental/gptoss/vllm" / name
    for name in ("gptoss-20b-gtm-research-lora-ep1-main-onebox.yaml", "gptoss-20b-gtm-research-lora-ep1-ttfs-onebox.yaml")
]
# What a key that neither recipe sets resolves to is the parser's default, alike in both scripts.
SHARED_KEYS = (
    "model_name_or_path",
    "reset_sinks",
    "chat_template",
    "expert_parallel_size",
    "use_peft",
    "lora_target_modules",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "use_rslora",
    "use_dora",
    "lora_modules_to_save",
)


def _config(path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


@pytest.mark.parametrize("grpo_recipe", GRPO_RECIPES, ids=lambda path: path.stem)
def test_the_sft_adapter_has_the_grpo_arms_shape(grpo_recipe):
    sft, grpo = _config(SFT_RECIPE), _config(grpo_recipe)
    assert sft.get("use_peft") is True
    differ = {key: (sft.get(key), grpo.get(key)) for key in SHARED_KEYS if sft.get(key) != grpo.get(key)}
    assert not differ, f"the SFT recipe and {grpo_recipe.name} differ on (sft, grpo): {differ}"
