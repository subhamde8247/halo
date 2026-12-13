"""Task rows for gtm_research from a gtm_bench task CSV, a JSONL file or a HuggingFace dataset. Only ``prompt`` (the
user message) and ``answer_format_block`` (appended to the system prompt) are ever shown to the model; the gold answer stays an opaque JSON string that only the grading rule reads, so a change of
gold shape needs no change here."""

import csv
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset

from halo.environments.tasks.gtm_research.grading import GRADING_RULES

# The gtm_bench task CSV columns this reader uses; the CSV also carries gold evidence and notes, which it never reads.
TASK_COLUMNS = (
    "task_id",
    "family",
    "prompt",
    "answer_format",
    "gold_answer",
    "grading",
    "companies",
    "company_domains",
)
# A row may name its grading rule; without one the rule is the family's.
GRADING_RULE_COLUMN = "grading_rule"
# Task set v3.2 rows carry the reply format here instead of in the prompt; the environment appends it to the system
# prompt. Empty for earlier task sets, whose rows get the plain system prompt.
ANSWER_FORMAT_BLOCK_COLUMN = "answer_format_block"
# Whether the row's episodes may pass search_job_board a function (true, false, or empty for a family it was never
# decided for); read only under the environment's job_board_function_filter per_task.
JOB_BOARD_FUNCTION_FILTER_COLUMN = "job_board_function_filter"
# The columns of a training row, as Halo's dataset reader and ``context_fields`` read them.
TRAINING_COLUMNS = ("prompt", "answer", "family", "task_id", GRADING_RULE_COLUMN, ANSWER_FORMAT_BLOCK_COLUMN)


@dataclass(frozen=True)
class TaskRow:
    task_id: str
    family: str
    prompt: str
    grading_rule: str
    gold: str
    """The gold answer as compact JSON text."""
    answer_format_block: str = ""


def _gold_text(value: Any) -> str:
    if isinstance(value, str):
        value = json.loads(value)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _gold_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _gold_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _gold_strings(item)


def gold_leaks(prompt: str, gold: str) -> list[str]:
    """Gold URLs the prompt quotes, and the whole gold answer if the prompt holds it: a quoted evidence URL hands the
    model its citation. Names are not checked, since a question names the companies its answer ranks or picks from.
    ``prompt`` is every text the model is shown: the user message and the answer format block."""
    text = prompt.lower()
    urls = {s for s in _gold_strings(json.loads(gold)) if s.lower().startswith(("http://", "https://"))}
    leaks = sorted(url for url in urls if url.lower() in text)
    return [*leaks, gold] if gold.lower() in text else leaks


def task_row(raw: Mapping[str, Any]) -> TaskRow:
    """One row from a task CSV row (``gold_answer``) or a training row (``answer``). Raises ``ValueError`` for a row with
    no gradable rule, no prompt, a gold answer that is not JSON, or gold text the prompt repeats."""
    task_id = str(raw.get("task_id") or "").strip()
    family = str(raw.get("family") or "").strip()
    rule = str(raw.get(GRADING_RULE_COLUMN) or family).strip()
    prompt = str(raw.get("prompt") or "")
    if rule not in GRADING_RULES:
        raise ValueError(f"task {task_id or '?'}: no grading rule {rule!r}; known: {', '.join(sorted(GRADING_RULES))}")
    if not prompt.strip():
        raise ValueError(f"task {task_id or '?'}: empty prompt")
    gold_cell = raw.get("gold_answer", raw.get("answer"))
    if gold_cell is None or gold_cell == "":
        raise ValueError(f"task {task_id or '?'}: no gold answer")
    try:
        gold = _gold_text(gold_cell)
    except ValueError as exc:
        raise ValueError(f"task {task_id or '?'}: gold answer is not JSON: {exc}") from None
    block = str(raw.get(ANSWER_FORMAT_BLOCK_COLUMN) or "").strip()
    leaks = gold_leaks(f"{prompt}\n{block}", gold)
    if leaks:
        raise ValueError(f"task {task_id or '?'}: the prompt repeats {len(leaks)} gold value(s)")
    return TaskRow(
        task_id=task_id, family=family, prompt=prompt, grading_rule=rule, gold=gold, answer_format_block=block
    )


def _raw_rows(source: str, split: str | None) -> Iterable[Mapping[str, Any]]:
    path = Path(source)
    if path.suffix == ".csv" and path.is_file():
        csv.field_size_limit(1 << 26)
        with path.open(newline="", encoding="utf-8") as fh:
            yield from csv.DictReader(fh)
        return
    if path.suffix == ".jsonl" and path.is_file():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
        return
    if path.exists():
        raise ValueError(f"{source}: read a .csv or .jsonl file, or name a HuggingFace dataset")
    yield from load_dataset(source, split=split or "train")


def read_task_rows(
    source: str,
    split: str | None = None,
    families: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[TaskRow]:
    """Rows of a ``.csv`` or ``.jsonl`` file, or of a HuggingFace dataset's ``split``, in file order, optionally only
    ``families`` and at most ``limit``."""
    wanted = set(families) if families else None
    rows: list[TaskRow] = []
    for raw in _raw_rows(source, split):
        if wanted is not None and raw.get("family") not in wanted:
            continue
        rows.append(task_row(raw))
        if limit is not None and len(rows) >= limit:
            break
    return rows


def training_row(row: TaskRow) -> dict[str, str]:
    """The dataset row Halo trains on: ``answer`` reaches only the episode context, never a message, and
    ``answer_format_block`` reaches the system prompt through ``context_fields``."""
    return {
        "prompt": row.prompt,
        "answer": row.gold,
        "family": row.family,
        "task_id": row.task_id,
        GRADING_RULE_COLUMN: row.grading_rule,
        ANSWER_FORMAT_BLOCK_COLUMN: row.answer_format_block,
    }


# The one file that names the current task sets (examples/grpo/environmental/gtm-research/task_set.env).
TASK_SET_FILE = Path(__file__).resolve().parents[4] / "examples/grpo/environmental/gtm-research/task_set.env"
# The sets the published dataset was built from, used when TASK_SET_FILE, which git does not track, is absent.
PUBLISHED_TASK_SET = ("v3_5", "ext_v4", "2026-12-03", "2026-12-05")


@dataclass(frozen=True)
class TaskSet:
    """The task sets a dataset build reads: ``name`` for the default config, ``ext_name`` for the variant config, and
    Linkup Rewind's day for each."""

    name: str
    ext_name: str
    rewind_as_of: str
    ext_rewind_as_of: str

    def files(self, gtm_bench: str | Path) -> dict[str, Path]:
        """The builder's input files under a gtm_bench checkout. Raises ``FileNotFoundError`` naming every missing file
        and the task set, so a build never falls back to an older set."""
        data = Path(gtm_bench) / "data"
        files = {
            "train": data / f"tasks_{self.name}_train.csv",
            "test": data / f"tasks_{self.name}_eval.csv",
            "heldout": data / f"tasks_{self.name}_heldout_people_count.csv",
            "variant_train": data / f"tasks_{self.ext_name}_train.csv",
            "variant_test": data / f"tasks_{self.ext_name}_eval.csv",
        }
        missing = [str(p) for p in files.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"task sets {self.name} and {self.ext_name} (from {TASK_SET_FILE.name}) are not built yet: missing "
                + ", ".join(missing)
            )
        return files


def read_task_set(path: str | Path = TASK_SET_FILE) -> TaskSet:
    """The ``KEY=value`` lines of a task-set file. Raises ``ValueError`` naming a missing key."""
    if Path(path) == TASK_SET_FILE and not TASK_SET_FILE.is_file():
        return TaskSet(*PUBLISHED_TASK_SET)
    values: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    keys = ("GTM_TASK_SET", "GTM_EXT_TASK_SET", "GTM_REWIND_AS_OF", "GTM_EXT_REWIND_AS_OF")
    missing = [k for k in keys if not values.get(k)]
    if missing:
        raise ValueError(f"{path} sets no {', '.join(missing)}")
    return TaskSet(*(values[k] for k in keys))
