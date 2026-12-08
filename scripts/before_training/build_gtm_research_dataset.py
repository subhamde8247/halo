#!/usr/bin/env python
"""Build the gtm_research training dataset from gtm_bench task CSVs.

Each row becomes ``prompt``, ``answer`` (the gold answer as compact JSON), ``family``, ``task_id``, ``grading_rule``
and ``answer_format_block`` (empty for task sets before v3.2). Only ``prompt`` and ``answer_format_block`` reach the
model; a row whose prompt or block repeats a gold value is refused. Writes ``train.jsonl`` and ``test.jsonl`` to
``--output_dir``, with ``--overfit_tasks N`` an ``overfit<N>.jsonl`` holding N train tasks drawn round-robin across
families (``--overfit_task_ids <csv>`` instead takes the train or variant-train rows whose ``task_id`` the CSV lists,
in its order, written and pushed as ``--overfit_config``), with ``--heldout`` a ``heldout.jsonl`` kept out of both
splits, and with ``--variant_train`` and ``--variant_test`` a second task set as ``<variant_config>_train.jsonl`` and
``<variant_config>_test.jsonl``.
``--gtm_bench <checkout>`` reads the task sets ``examples/grpo/environmental/gtm-research/task_set.env`` names:
``data/tasks_<set>_{train,eval}.csv``, ``data/tasks_<set>_heldout_people_count.csv`` and the ext set's train and eval
files as the variant, pushed under the ext set's name; it stops, naming them, when any is missing.
``--arm_dir <dir>`` (with ``--gtm_bench``) also writes an arm config, ``--arm_config``: its train split is
``<dir>/schedule.csv`` in file order, a task listed once per slot it fills, and its test split ``<dir>/eval.csv``; each
row is found by its ``train_set`` column in ``data/tasks_<train_set>_train.csv`` (``_eval.csv`` for the test split) and
carries the list's ``job_board_function_filter`` column, as ``<arm_config>_train.jsonl`` and ``<arm_config>_test.jsonl``.
``--push_to_hub <repo>`` uploads the splits as the default config, the overfit file as config ``overfit<N>`` or
``--overfit_config`` (split ``train``), the held-out file as config ``heldout`` (split ``test``), the variant as
config ``<variant_config>`` (splits ``train`` and ``test``) and the arm as config ``<arm_config>`` (the same).

    python scripts/before_training/build_gtm_research_dataset.py \\
        --gtm_bench <gtm_bench checkout> --output_dir <outside the repo>/gtm-research-rl --overfit_tasks 32
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from datasets import Dataset, DatasetDict

from halo.environments.tasks.gtm_research.task_rows import (
    JOB_BOARD_FUNCTION_FILTER_COLUMN,
    TASK_SET_FILE,
    TaskRow,
    read_task_rows,
    read_task_set,
    training_row,
)
from halo.log import configure_cli_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--gtm_bench", default=None, help=f"gtm_bench checkout; its task files of the sets {TASK_SET_FILE.name} names"
    )
    parser.add_argument("--train", default=None, help="Task CSV, JSONL or dataset for the train split")
    parser.add_argument("--test", default=None, help="Task CSV, JSONL or dataset for the test split")
    parser.add_argument("--output_dir", required=True, help="Where the JSONL files go; keep it outside the repo")
    parser.add_argument(
        "--heldout", default=None, help="Task CSV, JSONL or dataset kept out of training and the test split"
    )
    parser.add_argument(
        "--variant_train", default=None, help="Task CSV, JSONL or dataset for the variant's train split"
    )
    parser.add_argument("--variant_test", default=None, help="Task CSV, JSONL or dataset for the variant's test split")
    parser.add_argument(
        "--variant_config",
        default=None,
        help="Config name the variant is written and pushed as (default: the ext set)",
    )
    parser.add_argument("--overfit_tasks", type=int, default=0, help="Also write N train tasks, every family (0 = no)")
    parser.add_argument(
        "--overfit_task_ids",
        default=None,
        help="CSV with a task_id column: the overfit config is these train or variant-train tasks, in file order",
    )
    parser.add_argument(
        "--overfit_config", default=None, help="Config name of the overfit file (default: overfit<number of tasks>)"
    )
    parser.add_argument(
        "--arm_dir",
        default=None,
        help="Directory with schedule.csv (train, in order) and eval.csv (test), each with task_id, train_set and "
        "job_board_function_filter; needs --gtm_bench",
    )
    parser.add_argument("--arm_config", default="main_arm", help="Config name of the arm (default: main_arm)")
    parser.add_argument("--push_to_hub", default=None, help="Dataset repo to upload to (private)")
    args = parser.parse_args()
    task_set = read_task_set()
    if args.gtm_bench is not None:
        try:
            files = task_set.files(args.gtm_bench)
        except FileNotFoundError as exc:
            parser.error(str(exc))
        for name, path in files.items():
            if getattr(args, name) is None:
                setattr(args, name, str(path))
    if args.train is None or args.test is None:
        parser.error("pass --gtm_bench, or --train and --test")
    if args.variant_config is None:
        args.variant_config = task_set.ext_name
    if (args.variant_train is None) != (args.variant_test is None):
        parser.error("--variant_train and --variant_test go together")
    if args.overfit_task_ids and args.overfit_tasks:
        parser.error("--overfit_tasks and --overfit_task_ids exclude each other")
    if args.arm_dir and not args.gtm_bench:
        parser.error("--arm_dir reads the task files under --gtm_bench")
    # A train_set column in the id file is checked against the set each task was found in.
    args.train_set_names = {"train": task_set.name, "variant_train": task_set.ext_name} if args.gtm_bench else {}
    return args


def overfit_subset(rows: list[TaskRow], n: int) -> list[TaskRow]:
    """``n`` rows taken one family at a time in sorted family order, each family's rows in file order."""
    by_family: dict[str, list[TaskRow]] = defaultdict(list)
    for row in rows:
        by_family[row.family].append(row)
    queues = [list(by_family[family]) for family in sorted(by_family)]
    picked: list[TaskRow] = []
    while len(picked) < n and any(queues):
        for queue in queues:
            if queue and len(picked) < n:
                picked.append(queue.pop(0))
    return picked


def overfit_by_ids(
    wanted: list[dict[str, str]], sources: dict[str, list[TaskRow]], set_names: dict[str, str]
) -> list[TaskRow]:
    """The rows of ``sources`` whose task_id ``wanted`` lists, in ``wanted`` order. Refuses an id listed twice, found in
    no source or in two, and a ``train_set`` value that is not the name ``set_names`` gives the source it was found in."""
    by_id: dict[str, tuple[str, TaskRow]] = {}
    for source, rows in sources.items():
        for row in rows:
            if row.task_id in by_id:
                raise SystemExit(f"task {row.task_id} is in both {by_id[row.task_id][0]} and {source}")
            by_id[row.task_id] = (source, row)
    picked: list[TaskRow] = []
    seen: set[str] = set()
    for entry in wanted:
        task_id = (entry.get("task_id") or "").strip()
        if task_id in seen:
            raise SystemExit(f"overfit task {task_id} is listed twice")
        seen.add(task_id)
        if task_id not in by_id:
            raise SystemExit(f"overfit task {task_id!r} is in none of {', '.join(sources)}")
        source, row = by_id[task_id]
        listed_set = (entry.get("train_set") or "").strip()
        if listed_set and source in set_names and listed_set != set_names[source]:
            raise SystemExit(f"overfit task {task_id} is listed as {listed_set} but is in {set_names[source]}")
        picked.append(row)
    return picked


def read_id_file(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        entries = list(csv.DictReader(fh))
    if not entries or "task_id" not in entries[0]:
        raise SystemExit(f"{path} has no task_id column or no rows")
    return entries


def arm_rows(entries: list[dict[str, str]], gtm_bench: str, split: str) -> list[dict[str, str]]:
    """The training row of each entry, in order, with its ``job_board_function_filter``: the task is read from
    ``data/tasks_<train_set>_<split>.csv``. Refuses an entry whose task is not there."""
    data = Path(gtm_bench) / "data"
    by_set: dict[str, dict[str, TaskRow]] = {}
    out = []
    for entry in entries:
        train_set = (entry.get("train_set") or "").strip()
        if train_set not in by_set:
            path = data / f"tasks_{train_set}_{split}.csv"
            if not path.is_file():
                raise SystemExit(f"arm task {entry.get('task_id')!r}: no {path}")
            by_set[train_set] = {row.task_id: row for row in read_task_rows(str(path))}
        row = by_set[train_set].get((entry.get("task_id") or "").strip())
        if row is None:
            raise SystemExit(f"arm task {entry.get('task_id')!r} is not in tasks_{train_set}_{split}.csv")
        flag = (entry.get(JOB_BOARD_FUNCTION_FILTER_COLUMN) or "").strip().lower()
        if flag not in ("true", "false", ""):
            raise SystemExit(f"arm task {row.task_id}: job_board_function_filter must be true, false or empty")
        out.append({**training_row(row), JOB_BOARD_FUNCTION_FILTER_COLUMN: flag})
    return out


def refuse_shared_ids(splits: dict[str, list[TaskRow]]) -> None:
    seen: dict[str, str] = {}
    for name, rows in splits.items():
        for row in rows:
            if row.task_id in seen:
                raise SystemExit(f"task {row.task_id} is in both {seen[row.task_id]} and {name}")
            seen[row.task_id] = name


def dataset(rows: list[TaskRow]) -> Dataset:
    return Dataset.from_list([training_row(r) for r in rows])


def write_jsonl(path: Path, rows: list[TaskRow]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(training_row(row), ensure_ascii=False) + "\n")


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    splits = {"train": read_task_rows(args.train), "test": read_task_rows(args.test)}
    if args.heldout:
        splits["heldout"] = read_task_rows(args.heldout)
    refuse_shared_ids(splits)
    variant: dict[str, list[TaskRow]] = {}
    if args.variant_train:
        variant = {"train": read_task_rows(args.variant_train), "test": read_task_rows(args.variant_test)}
        refuse_shared_ids(variant)
    train, test, heldout = splits["train"], splits["test"], splits.get("heldout", [])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "test.jsonl", test)
    if args.overfit_task_ids:
        sources = {"train": train, **({"variant_train": variant["train"]} if variant else {})}
        overfit = overfit_by_ids(read_id_file(args.overfit_task_ids), sources, args.train_set_names)
    else:
        overfit = overfit_subset(train, args.overfit_tasks) if args.overfit_tasks > 0 else []
    overfit_config = args.overfit_config or f"overfit{args.overfit_tasks or len(overfit)}"
    if overfit:
        write_jsonl(out / f"{overfit_config}.jsonl", overfit)
    if heldout:
        write_jsonl(out / "heldout.jsonl", heldout)
    for split, rows in variant.items():
        write_jsonl(out / f"{args.variant_config}_{split}.jsonl", rows)
    arm: dict[str, list[dict[str, str]]] = {}
    if args.arm_dir:
        arm = {
            "train": arm_rows(read_id_file(str(Path(args.arm_dir) / "schedule.csv")), args.gtm_bench, "train"),
            "test": arm_rows(read_id_file(str(Path(args.arm_dir) / "eval.csv")), args.gtm_bench, "eval"),
        }
        shared = {r["task_id"] for r in arm["train"]} & {r["task_id"] for r in arm["test"]}
        if shared:
            raise SystemExit(f"arm tasks in both splits: {', '.join(sorted(shared))}")
        for split, rows in arm.items():
            with (out / f"{args.arm_config}_{split}.jsonl").open("w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = f"train {len(train)}, test {len(test)}, {overfit_config} {len(overfit)}, heldout {len(heldout)}"
    if variant:
        summary += f", {args.variant_config} train {len(variant['train'])}, test {len(variant['test'])}"
    if arm:
        summary += f", {args.arm_config} train {len(arm['train'])}, test {len(arm['test'])}"
    print(f"{summary} rows -> {out}")
    if args.push_to_hub:
        DatasetDict(train=dataset(train), test=dataset(test)).push_to_hub(args.push_to_hub, private=True)
        if overfit:
            DatasetDict(train=dataset(overfit)).push_to_hub(args.push_to_hub, config_name=overfit_config, private=True)
        if heldout:
            DatasetDict(test=dataset(heldout)).push_to_hub(args.push_to_hub, config_name="heldout", private=True)
        if variant:
            DatasetDict(train=dataset(variant["train"]), test=dataset(variant["test"])).push_to_hub(
                args.push_to_hub, config_name=args.variant_config, private=True
            )
        if arm:
            DatasetDict(train=Dataset.from_list(arm["train"]), test=Dataset.from_list(arm["test"])).push_to_hub(
                args.push_to_hub, config_name=args.arm_config, private=True
            )


if __name__ == "__main__":
    main()
