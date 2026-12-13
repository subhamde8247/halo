"""scripts/before_training/generate_gtm_research_tasks.py on made-up boards, labels and pool rows: the pool is served
before new tasks, --skip-pool and --offset move past it, a company and function an excluded row asks is never asked
again, generated hiring rows turn the function filter on, a pool-only family stops at the pool, every row converts
through task_rows, and a seed fixes the output. All inputs are local directories, so no test reaches the network."""

import gzip
import json

import pandas as pd
import pyarrow.parquet as pq
import pytest

from tests.common.repo import load_script_module

gen = load_script_module(
    "scripts/before_training/generate_gtm_research_tasks.py", "generate_gtm_research_tasks", register=True
)
task_rows = gen.fork_module("task_rows")

DAY = "2026-12-05"
# Ten made-up companies whose software posts both labellers agree on: two groups of five, every pair apart.
HIRING = [
    ("Alder Freight", 3), ("Birchwood Kettles", 4), ("Cobalt Orchard", 6), ("Dunmore Ferries", 8),
    ("Elmstead Pottery", 11), ("Fernhill Looms", 15), ("Gorsebrook Mills", 20), ("Hollin Quarry", 27),
    ("Ivybridge Ropes", 36), ("Juniper Tannery", 48),
]  # fmt: skip
TEAM_COMPANY = "Kestrel Glassworks"


def board(rid, name, jobs):
    return {
        "record_id": rid,
        "company_name": name,
        "company_domain": f"{name.lower().replace(' ', '')}.example",
        "board": {"provider": "greenhouse", "slug": rid},
        "identity": {"status": "match"},
        "snapshot_date": DAY,
        "truncated": False,
        "jobs": jobs,
    }


def team_jobs():
    """Two teams with two posts naming Snowflake each, one team with posts that name nothing, four other posts."""
    teams = ["Payments Ledger Team"] * 2 + ["Fraud Detection Team"] * 2 + ["Pricing Experiments Team"] * 2
    jobs = []
    for i in range(10):
        text = "We build pipelines on Snowflake." if i < 4 else "We build things."
        jobs.append({"id": str(i), "title": f"Role {i}", "location": "Springfield", "text": text})
    return jobs, teams


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("gtm_gen")
    boards, labels, fn_rows, team_rows = root / "boards", root / "labels", [], []
    boards.mkdir()
    labels.mkdir()
    for i, (name, n) in enumerate(HIRING):
        rid = f"b{i:02d}"
        jobs = [{"id": str(k), "title": f"Engineer {k}", "location": "Remote"} for k in range(n)]
        fn_rows += [(rid, j["id"], "swd", "swd") for j in jobs]
        (boards / f"{rid}.json.gz").write_bytes(gzip.compress(json.dumps(board(rid, name, jobs)).encode()))
    jobs, teams = team_jobs()
    fn_rows += [("t00", j["id"], "legal", "mkt") for j in jobs]
    team_rows += [("t00", str(k), [t]) for k, t in enumerate(teams)]
    (boards / "t00.json.gz").write_bytes(gzip.compress(json.dumps(board("t00", TEAM_COMPANY, jobs)).encode()))
    pd.DataFrame(fn_rows, columns=["record_id", "job_id", "function_a", "function_b"]).to_parquet(
        labels / "function_labels.parquet"
    )
    pd.DataFrame(team_rows, columns=["record_id", "job_id", "hiring_teams"]).to_parquet(labels / "team_labels.parquet")

    pool = root / "pool"
    pool.mkdir()
    pool_rows = [
        pool_row(
            "POOL-HR-1", "hiring_rank_range", "hiring_rank_range_tied", {"function": "sales", "counts": []}, "true"
        ),
        pool_row("POOL-TT-1", "team_tech", "team_tech_norm", {"company": "Nobody", "tech": "Datadog", "yes": []}, ""),
        pool_row("POOL-FS-1", "funding_screen", "funding_screen", {"rounds": []}, ""),
    ]
    pd.DataFrame(pool_rows).to_parquet(pool / "test-00000-of-00001.parquet")
    empty = root / "published"
    empty.mkdir()
    return {"boards": boards, "labels": labels, "pool": pool, "published": empty, "root": root}


def pool_row(task_id, family, rule, gold, flag):
    return {
        "prompt": f"Question {task_id} about a few accounts.",
        "answer": json.dumps(gold),
        "family": family,
        "task_id": task_id,
        "grading_rule": rule,
        "answer_format_block": "",
        "job_board_function_filter": flag,
    }


def run(inputs, tmp_path, capsys, *args, exclude=None, out="tasks.parquet"):
    path = tmp_path / out
    argv = ["--out", str(path), "--seed", "3", "--pool", str(inputs["pool"]), "--boards", str(inputs["boards"])]
    argv += ["--labels", str(inputs["labels"]), "--exclude", str(exclude or inputs["published"]), *args]
    assert gen.main(argv) == 0
    summary = capsys.readouterr().out.strip().splitlines()[-1]
    rows = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype=str, keep_default_na=False)
    return rows.to_dict("records"), summary


def generated_companies(rows):
    return {c["name"] for r in rows if r["task_id"].startswith("GEN-HR") for c in json.loads(r["answer"])["counts"]}


def test_the_pool_comes_first_then_new_hiring_tasks_with_the_filter_on(inputs, tmp_path, capsys):
    rows, summary = run(inputs, tmp_path, capsys, "--family", "hiring_rank_range", "--n", "3")
    assert [r["task_id"] for r in rows] == ["POOL-HR-1", "GEN-HR-0001", "GEN-HR-0002"]
    assert {r["job_board_function_filter"] for r in rows} == {"true"}
    assert summary.startswith("hiring_rank_range: 1 from the pool (1 available), 2 generated, 3 written")
    assert generated_companies(rows) == {name for name, _ in HIRING}


def test_skip_pool_and_offset_move_past_the_pool(inputs, tmp_path, capsys):
    skipped, summary = run(inputs, tmp_path, capsys, "--family", "hiring_rank_range", "--n", "1", "--skip-pool")
    assert [r["task_id"] for r in skipped] == ["GEN-HR-0001"]
    assert "0 from the pool (1 available), 1 generated" in summary
    offset, _ = run(inputs, tmp_path, capsys, "--family", "hiring_rank_range", "--n", "1", "--offset", "1")
    assert [r["task_id"] for r in offset] == ["GEN-HR-0001"]


def test_a_company_and_function_an_excluded_row_asks_is_not_asked_again(inputs, tmp_path, capsys):
    published = tmp_path / "published"
    published.mkdir()
    gold = {"function": "swd", "counts": [{"name": "Alder Freight", "domain": "alderfreight.example"}]}
    row = pool_row("PUB-HR-1", "hiring_rank_range", "hiring_rank_range_tied", gold, "false")
    pd.DataFrame([row]).to_parquet(published / "test-00000-of-00001.parquet")
    rows, summary = run(inputs, tmp_path, capsys, "--family", "hiring_rank_range", "--n", "3", exclude=published)
    assert "Alder Freight" not in generated_companies(rows)
    # Nine companies left make one group of five.
    assert [r["task_id"] for r in rows] == ["POOL-HR-1", "GEN-HR-0001"]
    assert "only 1 new tasks qualified" in summary


def test_team_tech_builds_past_the_pool_from_the_hiring_teams(inputs, tmp_path, capsys):
    rows, summary = run(inputs, tmp_path, capsys, "--family", "team_tech", "--n", "2")
    assert [r["task_id"] for r in rows] == ["POOL-TT-1", "GEN-TT-0001"]
    gold = json.loads(rows[1]["answer"])
    assert (gold["company"], gold["tech"]) == (TEAM_COMPANY, "Snowflake")
    assert {y["name"] for y in gold["yes"]} == {"Payments Ledger Team", "Fraud Detection Team"}
    assert rows[1]["job_board_function_filter"] == ""
    assert "1 from the pool (1 available), 1 generated" in summary


def test_a_pool_only_family_stops_at_the_pool(inputs, tmp_path, capsys):
    rows, summary = run(inputs, tmp_path, capsys, "--family", "funding_screen", "--n", "5")
    assert [r["task_id"] for r in rows] == ["POOL-FS-1"]
    assert "funding_screen cannot be generated past the pool, so this stops at 1 of 5" in summary


@pytest.mark.parametrize("out", ["tasks.parquet", "tasks.csv"])
def test_every_row_converts_through_task_rows(inputs, tmp_path, capsys, out):
    hiring, _ = run(inputs, tmp_path, capsys, "--family", "hiring_rank_range", "--n", "3", out=out)
    team, _ = run(inputs, tmp_path, capsys, "--family", "team_tech", "--n", "2", out=out)
    for raw in hiring + team:
        assert task_rows.training_row(task_rows.task_row(raw))["task_id"] == raw["task_id"]


def test_the_parquet_has_the_published_columns_as_plain_strings(inputs, tmp_path, capsys):
    run(inputs, tmp_path, capsys, "--family", "hiring_rank_range", "--n", "2")
    schema = pq.read_schema(tmp_path / "tasks.parquet")
    assert schema.names == list(gen.COLUMNS)
    assert {str(t) for t in schema.types} == {"string"}


def test_the_same_seed_gives_the_same_rows(inputs, tmp_path, capsys):
    first, _ = run(inputs, tmp_path, capsys, "--family", "hiring_rank_range", "--n", "3", out="a.parquet")
    second, _ = run(inputs, tmp_path, capsys, "--family", "hiring_rank_range", "--n", "3", out="b.parquet")
    assert first == second
