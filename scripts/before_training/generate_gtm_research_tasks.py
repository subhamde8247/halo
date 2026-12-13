#!/usr/bin/env python
"""Write gtm_research task rows: the held-back pool first, then new hiring_rank_range and team_tech tasks built from
the frozen job boards and their published labels. No model call and no API key.

    python scripts/before_training/generate_gtm_research_tasks.py --family hiring_rank_range --n 100 --seed 1 \\
        --out /tmp/gtm-tasks/hiring.parquet

Defaults read public Hugging Face datasets: the pool is subham8247/gtm-research-rl config fresh_v1 (83 hiring, 21 team
tech, 15 funding, 8 tech presence), boards and labels/ come from subham8247/gtm-research-frozen-boards, and the
published configs discovery_v1, mixed_v1 and tt_fs_v3 are excluded (a missing one is skipped with a warning).
--pool, --boards, --labels and --exclude each take a local directory instead.

Pool rows of the family come first in a seeded order. --offset skips that many, --skip-pool skips the pool. Past the
pool, hiring_rank_range and team_tech build new tasks (ids GEN-HR-0001, GEN-TT-0001); funding_screen and
tech_presence_v2 stop, since their keys came from sumble.com. A new task never repeats a company and function (hiring)
or company and product (team tech) that an excluded or pool row asks. Generated hiring rows turn the job function
filter on. --out writes parquet or CSV by extension, plus <out>.meta.jsonl with each new task's board record ids. The
same inputs and --seed give the same rows.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import gzip
import hashlib
import importlib
import importlib.util
import json
import random
import re
import sys
import types
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

GTM = "halo.environments.tasks.gtm_research"
COLUMNS = (
    "prompt",
    "answer",
    "family",
    "task_id",
    "grading_rule",
    "answer_format_block",
    "job_board_function_filter",
)
NEW_FAMILIES = ("hiring_rank_range", "team_tech")
POOL_ONLY_FAMILIES = ("funding_screen", "tech_presence_v2")
PREFIX = {"hiring_rank_range": "GEN-HR", "team_tech": "GEN-TT"}


# ---------------------------------------------------------------------------
# The fork's modules. halo/__init__ imports torch; when that fails, the stdlib-only module files load on their own.
# ---------------------------------------------------------------------------


REPO_ROOT = Path(__file__).resolve().parents[2]


def fork_module(name: str) -> types.ModuleType:
    """``halo.environments.tasks.gtm_research.<name>``; when importing ``halo`` fails (it needs torch), the module file
    loads on its own from this checkout."""
    full = f"{GTM}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    try:
        return importlib.import_module(full)
    except ImportError:
        pass
    path = REPO_ROOT / "halo/environments/tasks/gtm_research" / f"{name}.py"
    if not path.is_file():
        raise SystemExit(f"no {path}: run this script from a halo checkout")
    for pkg in ("halo", "halo.environments", "halo.environments.tasks", GTM):
        if pkg not in sys.modules or not hasattr(sys.modules[pkg], "__path__"):
            mod = types.ModuleType(pkg)
            mod.__path__ = [str(REPO_ROOT / pkg.replace(".", "/"))]
            sys.modules[pkg] = mod
    spec = importlib.util.spec_from_file_location(full, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[full]
        raise
    return mod


def grading() -> types.ModuleType:
    return fork_module("grading")


def normalize_name(name: Any) -> str:
    return grading().normalize_name(name)


# ---------------------------------------------------------------------------
# Inputs: a local directory or a Hugging Face dataset repo ("repo" or "repo:config")
# ---------------------------------------------------------------------------


POOL = "subham8247/gtm-research-rl:fresh_v1"
BOARDS = "subham8247/gtm-research-frozen-boards"
LABELS = "subham8247/gtm-research-frozen-boards:labels"
PUBLISHED = tuple(f"subham8247/gtm-research-rl:{c}" for c in ("discovery_v1", "mixed_v1", "tt_fs_v3"))


def resolve(source: str, pattern: str = "*") -> Path:
    """A local path, or a cached anonymous download of a public Hugging Face dataset: ``owner/name`` (files matching
    ``pattern`` at its root) or ``owner/name:folder`` (that folder)."""
    p = Path(source)
    if p.exists():
        return p
    repo, _, sub = source.partition(":")
    if source.startswith(("/", ".", "~")) or repo.count("/") != 1:
        raise SystemExit(f"{source}: no such local path, and not a Hugging Face dataset id")
    local = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{sub}/*" if sub else pattern]))
    return local / sub if sub else local


def load_boards(directory: Path) -> list[dict[str, Any]]:
    try:
        return fork_module("frozen_boards").load_records(directory)
    except (
        ImportError,
        AttributeError,
    ):  # the reader's own imports may need packages a data machine lacks
        return [json.loads(gzip.decompress(p.read_bytes())) for p in sorted(directory.glob("*.json.gz"))]


def read_task_files(source: Path) -> list[dict[str, Any]]:
    """Rows of every parquet or CSV file under `source`, each with `_file` set to its path."""
    files = [source] if source.is_file() else sorted([*source.rglob("*.parquet"), *source.rglob("*.csv")])
    rows: list[dict[str, Any]] = []
    for f in files:
        if f.suffix == ".parquet":
            for r in pd.read_parquet(f).to_dict("records"):
                rows.append({**r, "_file": str(f)})
        elif f.suffix == ".csv":
            csv.field_size_limit(1 << 30)
            with open(f, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if "family" in r and ("answer" in r or "gold_answer" in r):
                        rows.append({**r, "_file": str(f)})
    return rows


# ---------------------------------------------------------------------------
# Names and domains
# ---------------------------------------------------------------------------

LEGAL = (
    r"[,.]?\s+(inc\.?|incorporated|llc\.?|l\.l\.c\.|ltd\.?|limited|plc|corporation|corp\.?|n\.v\.|nv|s\.a\.|sa|ag|se|gmbh|"
    r"co\.|companies, inc\.|pcl\.?|s\.p\.a\.|spa|ab|oyj|asa|a/s|pvt\.? ltd\.?|private limited|s\.a\.s\.|sas|bv|b\.v\.)$"
)
SOCIAL = {
    "linkedin.com",
    "facebook.com",
    "instagram.com",
    "x.com",
    "twitter.com",
    "crunchbase.com",
    "youtube.com",
}
# Staffing, outsourcing and public-sector names whose posts are for clients or are not a company's own hiring.
EXCLUDE_NAME = re.compile(
    r"^city of |^state of |government|staffing|recruit|consult|outsourc|\bbpo\b|talent|manpower|workforce solutions|infotech|it services|"
    r"technologies private limited|software services",
    re.IGNORECASE,
)
# Vendors of the technologies asked about: their posts describe their own product.
VENDOR_NAMES = {
    "microsoft", "google", "alphabet", "amazon", "amazon web services", "oracle", "sap", "ibm", "salesforce",
    "snowflake", "databricks", "hubspot", "datadog", "dynatrace", "new relic", "tableau", "qlik", "informatica",
    "fivetran", "dbt labs", "clickhouse", "cisco", "talend", "matillion", "domo", "thoughtspot", "sisense",
}  # fmt: skip


def strip_legal(name: str) -> str:
    prev = None
    while prev != name:
        prev = name
        name = re.sub(LEGAL, "", name, flags=re.IGNORECASE).strip().rstrip(",").strip()
    if name.endswith("&"):
        name += " Co."
    return name


def is_latin(name: str) -> bool:
    return all("LATIN" in unicodedata.name(ch, "") for ch in name if ch.isalpha()) and any(ch.isalpha() for ch in name)


def display_name(name: str) -> str:
    name = re.sub(r"^([A-Z])\1(?=[a-z])", r"\1", " ".join(name.split()))
    short = strip_legal(name)
    return short if short else name


def host(url: str) -> str:
    h = (url or "").strip().lower()
    return re.sub(r"^https?://", "", h).split("/")[0].removeprefix("www.")


def registrable(url: str) -> str:
    labels = host(url).split(".")
    if len(labels) >= 3 and labels[-2] in ("co", "com", "org", "net", "gov", "ac") and len(labels[-1]) == 2:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:]) if len(labels) >= 2 else host(url)


def own_domain(url: str) -> str:
    d = registrable(url) if url else ""
    return "" if d in SOCIAL else d


def org_aliases(raw: str, shown: str, url: str) -> list[str]:
    out = [raw, strip_legal(raw)]
    out.append(re.sub(r",?\s+an?\s+\S+(\s+group)?\s+company$", "", raw, flags=re.IGNORECASE).strip())
    if own_domain(url) and len(registrable(url).split(".")[0]) >= 4:
        out.append(registrable(url).split(".")[0])
    seen, res = {shown.lower()}, []
    for a in out:
        a = " ".join(a.split())
        if a and a.lower() not in seen:
            seen.add(a.lower())
            res.append(a)
    return res


def usable(name: str) -> bool:
    if EXCLUDE_NAME.search(name):
        return False
    if normalize_name(display_name(name)) in VENDOR_NAMES:
        return False
    return is_latin(display_name(name))


_SQUASH = re.compile(r"[^a-z0-9]")


def squash(s: Any) -> str:
    return _SQUASH.sub("", str(s or "").lower())


# ---------------------------------------------------------------------------
# Prompt wording (task set v3.2 seller voice)
# ---------------------------------------------------------------------------

_SUFFIX = re.compile(
    r"\b(inc|llc|ltd|plc|gmbh|ag|sa|corp|corporation|co|group|holdings)\.?$",
    re.IGNORECASE,
)
_JOIN_LABEL = re.compile(r"^join(?!t)")
MAIN_SITE_DOMAINS = frozenset({"joinvoy.com", "joinmidi.com", "joinhomebase.com"})
SEPARATE_CAREERS_SITES = frozenset(
    {"coupang.jobs", "sixt.jobs", "grab.careers", "werkenbijcoolblue.nl", "werkenbijanwb.nl", "joinadventhealth.com",
     "amerilifecareers.com", "edisoncareers.com", "thewarehousecareers.co.nz"}
)  # fmt: skip
BANNED_PHRASES = (
    "scoring", "%", "score", "earn", "credit", "rescaled", "f1", "false positive", "wrong answer", "neither rewarded",
    "penalis", "counts once", "count once", "same title", "same location", "distinct", "first posted",
    "separately branded", "not counting", "accepted range", "factor of", "list position", "pairs", "job board",
    "careers page", "greenhouse", "lever", "ashby", "smartrecruiters", "workday", "linkedin", "job postings that name",
    "good evidence", "engineering blog", "case study", "postings are on", "lists its jobs", "roughly 10",
    "10 or more", "public web", "use only", "search, fetch", "json", "reply with", "{", "}", "evidence_url",
    "amount_usd", "does_not_use", "uses = ", "full number", "25000000", "sumble",
)  # fmt: skip
_BANNED_WORDS = re.compile(r"\b(?:true|false|null|string|integer)\b", re.IGNORECASE)
HIRING_FUNCTIONS = {
    # code: (short name, gloss a user adds)
    "swd": (
        "engineering and data",
        "software engineers, data engineers, data scientists and analysts",
    ),
    "sales": ("sales", "account executives, SDRs, sales engineers"),
    "mkt": ("marketing", ""),
    "fin": ("finance and accounting", ""),
    "hr": ("HR and recruiting", ""),
    "legal": ("legal and compliance", ""),
}
# The published team_tech prompts end with this sentence.
HIRING_TEAMS_SENTENCE = (
    "I want the actual hiring team names as the postings describe them, not broad departments like Engineering."
)
ANSWER_FORMAT_BLOCK = {
    "hiring_rank_range": (
        "Answer format for this task: finish with exactly one JSON object of this shape and nothing after it.\n"
        '{"ranking": [{"company": string, "count": integer}]}\n'
        "One entry per company, ordered from most to fewest. count is a whole number."
    ),
    "team_tech": (
        "Answer format for this task: finish with exactly one JSON object of this shape and nothing after it.\n"
        '{"teams": [{"name": string, "evidence_url": string}]}\n'
        "One entry per team."
    ),
}
GRADING_RULE = {
    "hiring_rank_range": "hiring_rank_range_tied",
    "team_tech": "team_tech_norm",
}
# Generated hiring rows turn search_job_board's function filter on; team tech never had the flag, so it stays "".
FUNCTION_FILTER = {"hiring_rank_range": "true", "team_tech": ""}


def banned_hits(text: str, names: Iterable[str]) -> list[str]:
    for n in sorted((n for n in names if n), key=len, reverse=True):
        text = text.replace(n, " ")
    low = text.lower()
    return [p for p in BANNED_PHRASES if p in low] + [m.group(0) for m in _BANNED_WORDS.finditer(text)]


def rng_for(task_id: str) -> random.Random:
    return random.Random(int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:16], 16))


def natural_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day} {calendar.month_name[d.month]} {d.year}"


def needs_domain(name: str, domain: str) -> bool:
    if not domain:
        return False
    core = _SUFFIX.sub("", name.strip()).strip()
    words = [w for w in re.split(r"[\s&+/-]+", core) if w]
    if len(words) <= 1:
        return True
    squashed = squash(core)
    stem = squash(domain.split(".")[0])
    return not (stem in squashed or squashed in stem)


def careers_domain(domain: str) -> bool:
    labels = [lab for lab in domain.strip().lower().split("/")[0].removeprefix("www.").split(".") if lab]
    if not labels:
        return False
    if labels[-1] in ("jobs", "careers"):
        return True
    return any(
        "career" in lab or "jobs" in lab or lab.startswith("werkenbij") or _JOIN_LABEL.match(lab)
        for lab in labels[:-1]
    )


def shown_domain(name: str, domain: str, main_domains: dict[str, set[str]]) -> str:
    """The domain a prompt may show beside `name`: a careers site is swapped for the company's one other non-careers
    domain on the boards, kept for a one-word name, else dropped."""
    d = domain.strip().lower()
    if not d or not careers_domain(d) or d in MAIN_SITE_DOMAINS:
        return domain
    others = main_domains.get(squash(name), set())
    if len(others) == 1:
        return next(iter(others))
    core = _SUFFIX.sub("", name.strip()).strip()
    if d not in SEPARATE_CAREERS_SITES and len([w for w in re.split(r"[\s&+/-]+", core) if w]) <= 1:
        return domain
    return ""


def display(name: str, domain: str, force_domain: bool = False) -> str:
    return f"{name} ({domain})" if domain and (force_domain or needs_domain(name, domain)) else name


def join_names(names: list[str], conj: str = "and") -> str:
    return "".join(names) if len(names) <= 1 else ", ".join(names[:-1]) + f" {conj} " + names[-1]


def hiring_prompt(task_id: str, fn: str, names: list[str], domains: list[str], as_of: str) -> str:
    short, gloss = HIRING_FUNCTIONS[fn]
    names_txt = join_names([display(n, d) for n, d in zip(names, domains, strict=True)])
    pasted = ", ".join(display(n, d, True) for n, d in zip(names, domains, strict=True))
    roles = f"{short} roles ({gloss})" if gloss else f"{short} roles"
    ind, d, f = (
        "accounts",
        natural_date(as_of),
        short,
    )  # the boards carry no industry: the neutral word
    options = [
        f"I'm prioritising these five {ind}: {pasted}. Which are hiring the most for {f} right now? Give me a rough count of open {roles} at each as of {d}, most to fewest.",
        f"Quick one for territory planning. How many open {roles} do {names_txt} each have as of {d}? Rank them from most to fewest.",
        f"We sell into {f} teams. Which of {names_txt} has the biggest {f} hiring push? Count the open {roles} at each as of {d} and rank them.",
        f"Can you compare open {roles} across {pasted}? A rough count per company as of {d} is fine, ranked highest first.",
        f"Before my pipeline review I'd like to see where the {f} hiring is. How many open {roles} does each of {names_txt} have as of {d}? Most to fewest.",
        f"Rank {names_txt} by how many {roles} they have open as of {d}, and include your count for each.",
    ]
    r = rng_for(task_id)
    return options[r.randrange(len(options))]


def team_tech_prompt(task_id: str, name: str, domain: str, tech: str, as_of: str, n: int = 8) -> str:
    c, t, d = display(name, domain), tech, natural_date(as_of)
    options = [
        f"Account research on {c}. Which teams there use {t} as of {d}? Up to {n}, with a link for each.",
        f"I'm trying to find who uses {t} inside {c}. Which teams, departments or business units work with {t} as of {d}? Give me up to {n}, with a source for each.",
        f"Which groups at {c} work with {t}? I want team names I can target, as of {d}. {n} at most, each with a link.",
        f"We sell to {t} users and {c} is on my list. Name the teams there that use {t} (up to {n}) as of {d}, and show me where you saw each one.",
        f"Which business units or teams at {c} rely on {t} as of {d}? Up to {n} please, with a supporting link per team.",
    ]
    r = rng_for(task_id)
    return options[r.randrange(len(options))] + " " + HIRING_TEAMS_SENTENCE


# ---------------------------------------------------------------------------
# Boards
# ---------------------------------------------------------------------------

# Workday career-site words that mark a site serving only part of the company's hiring.
PARTIAL_SITE_WORDS = (
    "campus", "student", "workstudy", "internship", "earlycareer", "graduate", "plant", "casino", "faculty",
    "apac", "emea", "latam",
)  # fmt: skip


def partial_site(board: dict[str, Any]) -> str | None:
    if board.get("provider") != "workday" or not board.get("site"):
        return None
    site = squash(board["site"]).replace(squash(board.get("slug")), "")
    return next((w for w in PARTIAL_SITE_WORDS if w in site), None)


@dataclass
class Board:
    rec: dict[str, Any]
    entity: dict[str, Any]

    @property
    def rid(self) -> str:
        return self.rec["record_id"]

    @property
    def jobs(self) -> list[dict[str, Any]]:
        return self.rec.get("jobs") or []

    def keys(self) -> set[str]:
        """Exclusion keys: domains and squashed names."""
        out = {
            f"n:{squash(self.entity['name'])}",
            f"n:{squash(self.rec.get('company_name'))}",
        }
        for d in (self.entity["domain"], self.rec.get("company_domain")):
            if d:
                out.add(f"d:{str(d).lower()}")
        return {k for k in out if k not in ("n:", "d:")}


def select_boards(records: list[dict[str, Any]], fn_a: dict, stats: Counter) -> list[Board]:
    """Boards a count-based gold may use. The published identity verdict replaces the recomputed one (which needed the
    source database's post volume); a Workday site for part of the hiring is skipped as before."""
    out = []
    stats["boards"] = len(records)
    for rec in sorted(records, key=lambda r: r["record_id"]):
        name = rec.get("company_name") or ""
        if (rec.get("identity") or {}).get("status") == "mismatch":
            stats["dropped: identity mismatch"] += 1
        elif partial_site(rec.get("board") or {}):
            stats["dropped: partial Workday site"] += 1
        elif rec.get("truncated"):
            stats["dropped: truncated"] += 1
        elif not rec.get("jobs"):
            stats["dropped: no posts"] += 1
        elif not usable(name):
            stats["dropped: staffing, vendor or script"] += 1
        elif not any((rec["record_id"], str(j.get("id"))) in fn_a for j in rec["jobs"]):
            stats["dropped: no labels"] += 1
        else:
            shown = display_name(name)
            dom = rec.get("company_domain") or ""
            out.append(
                Board(
                    rec,
                    {
                        "name": shown,
                        "aliases": org_aliases(name, shown, dom),
                        "domain": own_domain(dom),
                    },
                )
            )
    stats["boards used"] = len(out)
    return out


def main_domains(boards: list[Board]) -> dict[str, set[str]]:
    seen: dict[str, set[str]] = defaultdict(set)
    for b in boards:
        if b.entity["domain"] and not careers_domain(b.entity["domain"]):
            seen[squash(b.entity["name"])].add(b.entity["domain"].lower())
    return seen


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


@dataclass
class Labels:
    fn_a: dict[tuple[str, str], str | None]
    fn_b: dict[tuple[str, str], str | None]
    teams: dict[tuple[str, str], list[str]]
    geo: tuple[str, ...]  # place names, longest first


def load_labels(directory: Path) -> Labels:
    f = pd.read_parquet(directory / "function_labels.parquet")
    keys = list(zip(f.record_id, f.job_id, strict=True))
    fn_a = {k: v for k, v in zip(keys, f.function_a, strict=True) if v is not None}
    fn_b = {k: v for k, v in zip(keys, f.function_b, strict=True) if v is not None}
    t = pd.read_parquet(directory / "team_labels.parquet")
    teams = {(r, j): list(h) for r, j, h in zip(t.record_id, t.job_id, t.hiring_teams, strict=True)}
    geo: set[str] = set()
    gpath = directory / "geo_names.txt"
    if gpath.is_file():
        for line in gpath.read_text(encoding="utf-8").splitlines()[1:]:
            g = normalize_name(line)
            if g:
                geo.add(g)
    geo |= {"emea", "apac", "latam", "americas", "nordics", "benelux", "dach", "mena", "uk", "usa", "us", "anz",
            "asean", "iberia", "north america", "south america", "latin america", "europe", "asia", "africa",
            "middle east", "asia pacific", "india"}  # fmt: skip
    return Labels(fn_a, fn_b, teams, tuple(sorted(geo, key=lambda x: (-len(x), x))))


# ---------------------------------------------------------------------------
# Exclusion: what published and pool rows already ask
# ---------------------------------------------------------------------------

_PROMPT_DOMAIN = re.compile(r"\(([a-z0-9.-]+\.[a-z]{2,})\)", re.IGNORECASE)


def _gold(row: dict[str, Any]) -> Any:
    try:
        return json.loads(row.get("answer") or row.get("gold_answer") or "null")
    except ValueError:
        return None


def _name_keys(name: Any) -> set[str]:
    return {k for k in (f"n:{squash(name)}", f"n:{squash(normalize_name(name))}") if k != "n:"}


def _entities(value: Any, out: set[str]) -> None:
    if isinstance(value, dict):
        for k in ("name", "company"):
            if isinstance(value.get(k), str):
                out |= _name_keys(value[k])
        if isinstance(value.get("domain"), str) and value["domain"]:
            out.add(f"d:{value['domain'].lower()}")
        for k, v in value.items():
            if k not in ("yes", "grey", "aliases", "prior_top2"):
                _entities(v, out)
    elif isinstance(value, list):
        for v in value:
            _entities(v, out)


@dataclass
class Exclusion:
    hr: set[tuple[str, str]] = field(default_factory=set)  # (company key, function)
    tt: set[tuple[str, str]] = field(default_factory=set)  # (company key, product, case-folded)
    companies: set[str] = field(default_factory=set)  # any company in any row of any family
    train_companies: set[str] = field(default_factory=set)  # ... of a published train split

    def add(self, row: dict[str, Any], is_train: bool = False) -> None:
        gold = _gold(row)
        prompt = str(row.get("prompt") or "")
        keys: set[str] = {f"d:{d.lower()}" for d in _PROMPT_DOMAIN.findall(prompt)}
        _entities(gold, keys)
        for n, d in zip(
            str(row.get("companies") or "").split("|"),
            str(row.get("company_domains") or "").split("|"),
            strict=False,
        ):
            if n:
                keys |= _name_keys(n)
            if d:
                keys.add(f"d:{d.lower()}")
        self.companies |= keys
        if is_train:
            self.train_companies |= keys
        if not isinstance(gold, dict):
            return
        if row.get("family") in ("hiring_rank_range", "hiring_rank"):
            for c in gold.get("counts") or []:
                ck = _name_keys(c.get("name"))
                if c.get("domain"):
                    ck.add(f"d:{c['domain'].lower()}")
                self.hr |= {(k, gold.get("function")) for k in ck}
        elif row.get("family") == "team_tech":
            tech = str(gold.get("tech") or "").casefold()
            ck = _name_keys(gold.get("company")) | {f"d:{d.lower()}" for d in _PROMPT_DOMAIN.findall(prompt)}
            ck |= {f"d:{d.lower()}" for d in str(row.get("company_domains") or "").split("|") if d}
            self.tt |= {(k, tech) for k in ck}

    def hr_used(self, keys: set[str], fn: str) -> bool:
        return any((k, fn) in self.hr for k in keys)

    def tt_used(self, keys: set[str], tech: str) -> bool:
        return any((k, tech.casefold()) in self.tt for k in keys)


# ---------------------------------------------------------------------------
# hiring_rank_range gold: groups of five, ranges from two function labellers
# ---------------------------------------------------------------------------

FUNCTIONS = ("swd", "sales", "mkt", "fin", "hr", "legal")
HR_MIN_POSTS = 3  # every company in a group has >= 3 posts both labellers give the function
HR_GAP = 1.25  # the grader's gap
HR_MIN_SEPARATED = 7  # a group needs >= 7 of 10 pairs apart on the agreement ranges
HR_MIN_GRADED = 2  # ... and >= 2 pairs apart on the published ranges
HR_MAX_PER_COMPANY = 4  # a company sits in at most 4 tasks of one output
HR_MAX_PROMPT_AGREEMENT = 0.6
SHUFFLE_SEED = 20261204  # salts the shown order, as the published build did


def squash_ws(text: Any) -> str:
    return " ".join(str(text or "").split())


def dedupe_posts(rid: str, jobs: Iterable[dict[str, Any]]) -> list[tuple[str, str]]:
    seen: dict[tuple[str, str], tuple[str, str]] = {}
    for j in sorted(jobs, key=lambda j: str(j.get("id"))):
        title = squash_ws(j.get("title")).casefold()
        if not title:
            continue
        seen.setdefault((title, squash_ws(j.get("location")).casefold()), (rid, str(j.get("id"))))
    return sorted(seen.values())


def function_ranges(posts: Iterable[tuple[str, str]], la: dict, lb: dict) -> dict[str, tuple[int, int]]:
    out = {f: [0, 0] for f in FUNCTIONS}
    for p in posts:
        fa, fb = la.get(p), lb.get(p)
        for f in FUNCTIONS:
            out[f][0] += fa == f and fb == f
            out[f][1] += fa == f or fb == f
    return {f: (v[0], v[1]) for f, v in out.items()}


def range_separated(x: tuple[int, int], y: tuple[int, int], gap: float = HR_GAP) -> bool:
    (xlo, xhi), (ylo, yhi) = x, y
    return (yhi > 0 and xlo >= gap * yhi) or (xhi > 0 and ylo >= gap * xhi)


def spread_groups(
    items: list[tuple[str, int, int]],
) -> list[list[tuple[str, int, int]]]:
    """Groups of five (key, lo, hi): sorted by midpoint, five evenly spaced; a group with < HR_MIN_SEPARATED pairs apart
    sets its middle item aside and the draw repeats."""
    pool = sorted(items, key=lambda x: (x[1] + x[2], x[0]))
    out, tried = [], set()
    while len(pool) >= 5:
        idx = sorted({round(i * (len(pool) - 1) / 4) for i in range(5)})
        group = [pool[i] for i in idx]
        key = tuple(k for k, _, _ in group)
        if sum(range_separated(a[1:], b[1:]) for a, b in combinations(group, 2)) >= HR_MIN_SEPARATED:
            out.append(group)
            pool = [x for i, x in enumerate(pool) if i not in idx]
            continue
        if key in tried:
            break
        tried.add(key)
        pool = [x for i, x in enumerate(pool) if i != idx[2]]
    return out


def model_counts(rid: str, jobs: Iterable[dict[str, Any]], labels: dict, fn: str) -> dict[str, int]:
    titles, pairs, n = set(), set(), 0
    for j in jobs:
        title = squash_ws(j.get("title")).casefold()
        if not title or labels.get((rid, str(j.get("id")))) != fn:
            continue
        n += 1
        titles.add(title)
        pairs.add((title, squash_ws(j.get("location")).casefold()))
    return {"titles": len(titles), "title_location": len(pairs), "all": n}


def count_range(a: dict[str, int], b: dict[str, int]) -> tuple[int, list[int]]:
    return (a["title_location"] + b["title_location"] + 1) // 2, [
        min(a["titles"], b["titles"]),
        max(a["all"], b["all"]),
    ]


def shuffled(xs: list, salt: str) -> list:
    xs = list(xs)
    random.Random(f"{SHUFFLE_SEED}-{salt}").shuffle(xs)
    return xs


def prompt_agreement(shown: list[dict[str, Any]]) -> float:
    pairs = agree = 0
    for i, j in combinations(range(len(shown)), 2):
        x, y = tuple(shown[i]["count_range"]), tuple(shown[j]["count_range"])
        if range_separated(x, y):
            pairs += 1
            agree += x[0] >= y[1]
    return agree / pairs if pairs else 0.0


def hiring_gold(boards: list[Board], fn: str, labels: Labels) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """(gold, companies in the order the prompt lists them), or None when < HR_MIN_GRADED pairs are apart."""
    comps = []
    for bd in boards:
        a = model_counts(bd.rid, bd.jobs, labels.fn_a, fn)
        b = model_counts(bd.rid, bd.jobs, labels.fn_b, fn)
        count, rng = count_range(a, b)
        comps.append(dict(bd.entity, count=count, count_range=rng, _rid=bd.rid))
    if (
        sum(range_separated(tuple(x["count_range"]), tuple(y["count_range"])) for x, y in combinations(comps, 2))
        < HR_MIN_GRADED
    ):
        return None
    gold_order = sorted(comps, key=lambda c: (-c["count"], -c["count_range"][0], c["name"]))
    salt = f"gen-hr-{fn}-" + "-".join(c["_rid"] for c in comps)
    shown = shuffled(comps, salt)
    attempt = 0
    while (
        [c["_rid"] for c in shown] == [c["_rid"] for c in gold_order]
        or prompt_agreement(shown) > HR_MAX_PROMPT_AGREEMENT
    ) and attempt < 50:
        attempt += 1
        shown = shuffled(comps, f"{salt}-{attempt}")
    counts = [{k: c[k] for k in ("name", "aliases", "domain", "count", "count_range")} for c in gold_order]
    return {
        "function": fn,
        "snapshot_date": boards[0].rec["snapshot_date"],
        "counts": counts,
    }, shown


@dataclass
class Candidate:
    family: str
    gold: dict[str, Any]
    names: list[str]
    domains: list[str]
    rids: list[str]
    unseen: list[bool]  # per company: in no --exclude or pool row of any family
    in_train: list[bool]  # per company: in a published train split
    tech: str = ""


def hiring_candidates(boards: list[Board], labels: Labels, excl: Exclusion, stats: Counter) -> list[Candidate]:
    per = {bd.rid: function_ranges(dedupe_posts(bd.rid, bd.jobs), labels.fn_a, labels.fn_b) for bd in boards}
    by_rid = {bd.rid: bd for bd in boards}
    used: Counter = Counter()
    out = []
    for fn in FUNCTIONS:
        elig = [bd for bd in boards if per[bd.rid][fn][0] >= HR_MIN_POSTS]
        stats[f"pairs eligible ({fn})"] = len(elig)
        elig = [bd for bd in elig if not excl.hr_used(bd.keys(), fn)]
        stats[f"pairs unused ({fn})"] = len(elig)
        elig = [bd for bd in elig if used[bd.rid] < HR_MAX_PER_COMPANY]
        unseen = [bd for bd in elig if not bd.keys() & excl.companies]
        taken: set[str] = set()
        # Companies no published row names are grouped first; the rest are grouped with what is left.
        for tier in (unseen, elig):
            items = [(bd.rid, *per[bd.rid][fn]) for bd in tier if bd.rid not in taken]
            for group in spread_groups(items):
                rids = [k for k, _, _ in group]
                taken.update(rids)
                used.update(rids)
                stats["groups of five"] += 1
                built = hiring_gold([by_rid[r] for r in rids], fn, labels)
                if built is None:
                    stats["groups dropped: < 2 pairs apart on published ranges"] += 1
                    continue
                gold, shown = built
                shown_b = [by_rid[c["_rid"]] for c in shown]
                out.append(
                    Candidate(
                        "hiring_rank_range",
                        gold,
                        [c["name"] for c in shown],
                        [c["domain"] for c in shown],
                        [c["_rid"] for c in shown],
                        [not b.keys() & excl.companies for b in shown_b],
                        [bool(b.keys() & excl.train_companies) for b in shown_b],
                    )
                )
    stats["candidate tasks"] = len(out)
    return out


# ---------------------------------------------------------------------------
# team_tech gold: hiring units one labeller names, boilerplate drop, per-product cap
# ---------------------------------------------------------------------------

TEAM_MIN_HIRING_POSTS = 2
TT_MIN_TECH_POSTS = 2
TT_MIN_YES_TEAMS = 2
TT_MAX_YES = 6
TT_MIN_COMPANY_TEAMS = 2
TT_MAX_GREY = 40
TT_TECH_CAP = 25  # no product in more than this many tasks of one output
BOARD_WIDE_SHARE = 0.5
BOARD_WIDE_MIN_POSTS = 10
BOILERPLATE_SHARE = 0.5  # a product named in this share of the board's postings is every team's, so no task

# Products and the aliases matched as search_job_board matches a keyword. The first 13 are the published team_tech
# products with their task set v3 aliases; the rest are added for supply, with names that mean nothing else in a
# job posting (no bare "Spark", "Segment", "React", "Go" or "Workday").
TECH_ALIASES: dict[str, list[str]] = {
    "Snowflake": ["Snowflake Data Cloud", "Snowflake AI Data Cloud"],
    "Databricks": [
        "Databricks Lakehouse",
        "Databricks Data Intelligence Platform",
        "Azure Databricks",
    ],
    "Salesforce": [
        "Salesforce CRM",
        "Salesforce Sales Cloud",
        "Sales Cloud",
        "Service Cloud",
        "SFDC",
    ],
    "Datadog": [],
    "Google BigQuery": ["BigQuery", "GCP BigQuery", "Google Cloud BigQuery"],
    "Apache Kafka": ["Kafka", "Confluent Kafka"],
    "dbt": ["dbt Core", "dbt Cloud", "data build tool"],
    "Tableau": ["Tableau Software", "Salesforce Tableau"],
    "Microsoft Power BI": ["Power BI", "PowerBI"],
    "HubSpot": ["HubSpot CRM"],
    "Looker": ["Google Looker"],
    "Dynatrace": [],
    "New Relic": [],
    # added
    "Apache Airflow": ["Airflow"],
    "Apache Spark": ["PySpark"],
    "Terraform": ["HashiCorp Terraform"],
    "Kubernetes": ["K8s"],
    "Amazon Redshift": ["Redshift", "AWS Redshift"],
    "Fivetran": [],
    "Splunk": [],
    "PagerDuty": [],
    "Grafana": [],
    "Okta": [],
    "ServiceNow": [],
    "Zendesk": [],
    "Marketo": ["Adobe Marketo"],
    "Salesloft": [],
    "Twilio": [],
    "Stripe": [],
    "MongoDB": [],
    "PostgreSQL": ["Postgres"],
    "Elasticsearch": [],
    "Redis": [],
    "Figma": [],
    "NetSuite": ["Oracle NetSuite"],
    "Jira": ["Atlassian Jira"],
    "Ansible": [],
    "Apache Flink": ["Flink"],
    "Amazon SageMaker": ["SageMaker", "AWS SageMaker"],
    "Alteryx": [],
    "Gainsight": [],
    "Braze": [],
    "Mixpanel": [],
    "Google Analytics": ["GA4"],
    "SAP S/4HANA": ["S/4HANA", "S4HANA"],
}
ORIGINAL_PRODUCTS = tuple(list(TECH_ALIASES)[:13])
# Matched with case kept: DBT in capitals is dialectical behaviour therapy in healthcare posts.
CASE_SENSITIVE_ALIASES = {"dbt", "dbt Core", "dbt Cloud"}

UNIT_WORDS = frozenset(
    {"team", "teams", "group", "groups", "department", "departments", "dept", "division", "divisions",
     "organization", "organisation", "org", "unit", "units", "function", "squad", "tribe"}
)  # fmt: skip
_BRACKETS = re.compile(r"[(\[]([^)\]]*)[)\]]")
GENERIC_ONE_WORD = frozenset(
    {
        "data", "science", "engineering", "engineer", "software", "sales", "marketing", "it", "technology", "technologies",
        "tech", "finance", "financial", "operations", "ops", "product", "products", "analytics", "analytic", "digital",
        "information", "informatics", "business", "research", "development", "hr", "human", "resources", "people", "legal",
        "customer", "customers", "success", "support", "services", "service", "global", "enterprise", "corporate",
        "management", "platform", "platforms", "solutions", "systems", "security", "infrastructure", "cloud", "commercial",
        "strategy", "innovation", "design", "quality", "supply", "manufacturing", "intelligence", "ai", "ml", "insights",
        "reporting", "bi", "devops", "sre", "applications", "application", "web", "mobile", "backend", "frontend", "growth",
        "revenue", "accounting", "audit", "risk", "compliance", "procurement", "logistics", "administration", "admin",
        "communications", "office", "core", "central", "shared",
        "red", "blue", "green", "orange", "purple", "yellow", "black", "white", "gold", "silver",
        "clinical", "nursing", "medical", "pharmacy", "therapy", "behavioral", "health", "healthcare", "care", "dental",
        "retail", "store", "field", "partnerships", "partners", "partner", "alliances", "channel", "channels",
        "recruiting", "recruitment", "talent", "creative", "editorial", "content", "brand", "facilities", "maintenance",
        "production", "warehouse", "transportation", "transport", "fleet", "education", "training", "learning",
        "hospitality", "culinary", "kitchen", "events", "community", "delivery", "fulfillment", "sourcing", "purchasing",
        "treasury", "tax", "payroll", "benefits", "leadership", "executive", "safety", "regulatory", "quant", "trading",
        "project", "projects", "program", "programs", "pricing", "billing", "collections", "claims", "underwriting",
        "lending", "credit", "banking", "insurance", "investments", "advisory", "consulting", "android", "ios", "qa",
        "testing", "ux", "ui", "gtm", "revops", "fp&a", "fpa", "r&d", "rnd", "accounts", "account", "presales",
        "construction", "estimating", "preconstruction", "outreach", "experience", "crew", "staff", "studio",
        "labs", "lab", "network", "networking", "hardware", "firmware", "embedded", "robotics", "automation", "test",
        "integration", "integrations", "implementation", "onboarding", "client", "clients", "member", "members",
        "patient", "patients", "guest", "guests", "commerce", "ecommerce", "merchandising", "planning", "analysis",
        "communication", "media", "social", "video", "audio", "games", "gaming", "internal", "external",
    }
)  # fmt: skip
FACILITY_WORDS = frozenset(
    {"bakery", "bakeries", "store", "stores", "shop", "shops", "restaurant", "restaurants", "cafe", "cafes",
     "kitchen", "clinic", "clinics", "hospital", "hospitals", "facility", "campus", "branch", "branches",
     "depot", "showroom", "showrooms", "hotel", "hotels", "resort", "residence", "residential",
     "outpatient", "inpatient", "detox", "crew", "location", "locations", "plant", "plants",
     "dealership", "boutique", "gym", "studio", "salon", "spa", "school", "pharmacy", "franchise"}
)  # fmt: skip
GENERIC_LEADS = frozenset({"our", "your", "this", "my", "their", "a", "an"})
PERSON_LIKE = frozenset({"thomas"})
_PERSONAL = re.compile(r"[’']s\b|\bdr\.?\s|\bprof\.?\s", re.IGNORECASE)
# build_tasks_v3.team_ok's word lists.
TEAM_TAIL = {"team", "teams", "organization", "organisation", "org", "division", "department", "dept", "unit", "group",
             "function", "office", "tribe", "squad", "hub", "center", "centre", "practice", "area", "line", "segment",
             "business"}  # fmt: skip
GENERIC_FN = {
    "data", "science", "engineering", "engineer", "software", "sales", "marketing", "it", "technology", "technologies", "tech", "finance",
    "financial", "operations", "ops", "product", "products", "analytics", "analytic", "digital", "information", "informatics", "business",
    "research", "development", "r", "d", "hr", "human", "resources", "people", "legal", "customer", "customers", "success", "support",
    "services", "service", "global", "enterprise", "corporate", "management", "platform", "platforms", "solutions", "systems", "security",
    "infrastructure", "cloud", "commercial", "strategy", "innovation", "design", "quality", "supply", "chain", "manufacturing", "and", "of",
    "the", "for", "&", "team", "teams", "core", "central", "shared", "group", "intelligence", "ai", "ml", "machine", "learning", "insights",
    "reporting", "bi", "devops", "sre", "applications", "application", "web", "mobile", "backend", "frontend", "growth", "revenue",
    "accounting", "audit", "risk", "compliance", "procurement", "logistics", "administration", "admin", "communications", "office",
}  # fmt: skip
ROLE_NOUNS = {
    "manager", "director", "coordinator", "specialist", "representative", "architect", "analyst", "engineer", "developer",
    "scientist", "designer", "recruiter", "consultant", "administrator", "associate", "lead", "partner", "officer", "executive",
    "intern", "technician", "accountant", "advisor", "president", "owner", "bdr", "sdr", "ae",
}  # fmt: skip


def split_brackets(name: str) -> tuple[str, list[str]]:
    inner = [squash_ws(m) for m in _BRACKETS.findall(name) if squash_ws(m)]
    base = squash_ws(_BRACKETS.sub(" ", name))
    return (base or squash_ws(name)), inner


def _tokens(text: str) -> list[str]:
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower().replace("&", " and ")
    return re.findall(r"[a-z0-9+#]+", s)


def company_tokens(company: str, domain: str = "") -> set[str]:
    toks = set(normalize_name(company).split())
    if domain:
        toks.add(domain.split(".")[0].lower())
    return toks


def team_key(name: str, company: str = "") -> str:
    base, _ = split_brackets(name)
    toks = _tokens(base)
    if toks and toks[0] == "the":
        toks = toks[1:]
    ctoks = _tokens(company) if company else []
    if ctoks and len(toks) > len(ctoks) and toks[: len(ctoks)] == ctoks:
        toks = toks[len(ctoks) :]
    while len(toks) > 1 and toks[-1] in UNIT_WORDS:
        toks.pop()
    while len(toks) > 1 and toks[-1] in ("and", "of", "the"):
        toks.pop()
    return " ".join(toks)


@dataclass
class Team:
    key: str
    forms: Counter = field(default_factory=Counter)
    abbreviations: set[str] = field(default_factory=set)
    hiring_posts: set[str] = field(default_factory=set)

    @property
    def name(self) -> str:
        return min(
            self.forms,
            key=lambda f: (-self.forms[f], team_key(f) != self.key, len(f), f),
        )

    @property
    def aliases(self) -> list[str]:
        seen, out = {self.name.lower()}, []
        for f in sorted(self.forms, key=lambda f: (-self.forms[f], f)):
            if f.lower() not in seen:
                seen.add(f.lower())
                out.append(f)
        for a in sorted(self.abbreviations):
            if a.lower() not in seen:
                seen.add(a.lower())
                out.append(a)
        return out[:8]


def merge_teams(mentions: Iterable[tuple[str, str]], company: str = "") -> dict[str, Team]:
    teams: dict[str, Team] = {}
    for pid, raw in mentions:
        name = squash_ws(raw)
        if not name:
            continue
        key = team_key(name, company)
        if not key:
            continue
        t = teams.setdefault(key, Team(key))
        t.forms[name] += 1
        t.hiring_posts.add(pid)
        t.abbreviations.update(split_brackets(name)[1])
    by_abbrev: dict[str, str] = {}
    for key, t in teams.items():
        for a in t.abbreviations:
            ak = team_key(a, company)
            if ak and ak != key:
                by_abbrev.setdefault(ak, key)
    for ak, target in sorted(by_abbrev.items()):
        if ak in teams and target in teams and ak != target:
            src, dst = teams.pop(ak), teams[target]
            dst.forms.update(src.forms)
            dst.hiring_posts |= src.hiring_posts
            dst.abbreviations |= src.abbreviations
    return teams


def merge_similar(teams: list[Team], company: str = "") -> list[Team]:
    match = grading()._team_match
    out: list[Team] = []
    for t in sorted(teams, key=lambda t: (-len(t.hiring_posts), t.key)):
        for rep in out:
            same = rep.key.replace(" ", "") == t.key.replace(" ", "")
            if not same:
                same = match(t.name, {"name": rep.name, "aliases": rep.aliases}, company) or match(
                    rep.name, {"name": t.name, "aliases": t.aliases}, company
                )
            if same:
                rep.forms.update(t.forms)
                rep.hiring_posts |= t.hiring_posts
                rep.abbreviations |= t.abbreviations
                break
        else:
            out.append(t)
    return out


def location_tokens(locations: Iterable[str]) -> set[str]:
    skip = ("remote", "hybrid", "united", "states", "office", "onsite")
    return {t for loc in locations for t in _tokens(loc or "") if len(t) >= 4 and t not in skip}


def personal(team: Team, company: str = "") -> bool:
    return team.key in PERSON_LIKE or any(
        _PERSONAL.search(f.replace(company, " ") if company else f) for f in team.forms
    )


def geo_free(name: str, geo: tuple[str, ...]) -> str:
    s = f" {normalize_name(name)} "
    for g in geo:
        if f" {g} " in s:
            s = s.replace(f" {g} ", " ")
    return " ".join(s.split())


def is_job_title(name: str) -> bool:
    words = re.findall(r"[^\W\d_]+", re.sub(r"\([^)]*\)", " ", name.lower()))
    if not words or words[0] in TEAM_TAIL | {"equipo", "équipe", "equipe"} or words[-1] in TEAM_TAIL:
        return False
    chief = "chief" in words and ("officer" in words or words[-1] == "staff") and "office" not in words
    if chief or (len(words) > 2 and words[0] in ("head", "director", "vp") and words[1] == "of"):
        return True
    last = words[-1]
    return last in ROLE_NOUNS or (last.endswith("s") and last[:-1] in ROLE_NOUNS)


def team_ok(name: str, company: str, geo: tuple[str, ...]) -> str | None:
    if not is_latin(name) or len(name) > 80:
        return "script or length"
    if is_job_title(name):
        return "job title"
    ctoks = set(normalize_name(company).split())
    rest = [
        t
        for t in geo_free(name, geo).split()
        if t not in ctoks and t not in TEAM_TAIL and t not in ("and", "of", "the", "for", "in")
    ]
    if not rest:
        return "place or company name"
    if all(t in GENERIC_FN for t in rest):
        return "job family or function"
    return None


def team_drop_reason(
    team: Team,
    company: str,
    domain: str,
    locations: Iterable[str],
    company_posts: int,
    geo: tuple[str, ...],
) -> str | None:
    name, forms = team.name, list(team.forms)
    if any(_PERSONAL.search(f.replace(company, " ")) for f in forms):
        return "personal name"
    ctoks = company_tokens(company, domain)
    words = [t for t in _tokens(split_brackets(name)[0]) if t not in UNIT_WORDS and t not in ("the", "and", "of")]
    if not words or all(t in ctoks for t in words):
        return "company name"
    first = _tokens(name)[:1]
    if first and first[0] in GENERIC_LEADS or not any(len(t) >= 2 and t.isalpha() for t in team.key.split()):
        return "generic phrase or code"
    if team.key in PERSON_LIKE:
        return "personal name"
    if (
        company_posts
        and len(team.hiring_posts) >= BOARD_WIDE_MIN_POSTS
        and len(team.hiring_posts) >= BOARD_WIDE_SHARE * company_posts
    ):
        return "board-wide unit"
    key_words = [t for t in team.key.split() if t not in ctoks]
    if len(key_words) <= 1 and (not key_words or key_words[0] in GENERIC_ONE_WORD):
        return "one-word generic"
    if len(team.key.split()) == 1 and team.key in GENERIC_ONE_WORD:
        return "one-word generic"
    if {t for f in forms for t in _tokens(f)} & FACILITY_WORDS:
        return "facility or store"
    if set(team.key.split()) & (location_tokens(locations) - ctoks - GENERIC_ONE_WORD):
        return "facility or store"
    why = team_ok(name, company, geo)
    return f"v3: {why}" if why else None


def tech_matcher(tech: str, aliases: Iterable[str]):
    kp = fork_module("job_board_parsing").keyword_pattern
    pats = []
    terms: list[str] = []
    for t in [tech, *aliases]:
        if t and t.lower() not in {o.lower() for o in terms}:
            terms.append(t)
    for term in terms:
        p = kp(term)
        pats.append(re.compile(p.pattern) if term in CASE_SENSITIVE_ALIASES else p)
    # A match always holds a term's first word minus at most its last three letters (keyword_pattern only changes a
    # word's ending), so a substring test on the lower-cased text skips the regexes for most postings; it changes no
    # result, only the run time.
    firsts = [re.split(r"[\s\-_]+", t.strip())[0].lower() for t in terms]
    needles = [w[: max(3, len(w) - 3)] for w in firsts]

    def match(text: str | None) -> bool:
        if not text:
            return False
        low = _LOWER.get(text)
        if low is None:
            low = _LOWER[text] = text.lower()
        return any(n in low for n in needles) and any(p.search(text) for p in pats)

    return match


# Lower-cased posting texts, cleared per board by team_tech_candidates.
_LOWER: dict[str, str] = {}


def boilerplate_share(jobs: list[dict[str, Any]], tech: str) -> float:
    """Share of the board's postings whose title, team, department or text names the product or an alias, matched
    case-insensitively."""
    kp = fork_module("job_board_parsing").keyword_pattern
    pats = [kp(f) for f in [tech, *TECH_ALIASES.get(tech, [])]]
    n = sum(
        any(p.search(" ".join(str(j.get(k) or "") for k in ("title", "team", "department", "text"))) for p in pats)
        for j in jobs
    )
    return n / max(len(jobs), 1)


def team_tech_gold(
    kept: list[Team],
    other: list[tuple[str, set[str]]],
    post_text: dict[str, str],
    matches,
) -> dict[str, Any]:
    hits = {t.key: sorted(p for p in t.hiring_posts if matches(post_text.get(p, ""))) for t in kept}
    named = {t.key for t in kept if any(matches(f) for f in t.forms)}
    yes = sorted(
        (t for t in kept if len(hits[t.key]) >= TT_MIN_TECH_POSTS and t.key not in named),
        key=lambda t: (-len(hits[t.key]), t.name),
    )
    grey = [t.name for t in yes[TT_MAX_YES:]]
    grey += sorted(t.name for t in kept if t.key in named and hits[t.key])
    grey += sorted(t.name for t in kept if 0 < len(hits[t.key]) < TT_MIN_TECH_POSTS)
    grey += sorted({n for n, posts in other if any(matches(post_text.get(p, "")) for p in posts)})
    return {
        "yes": [{"name": t.name, "aliases": t.aliases, "posts": len(hits[t.key])} for t in yes[:TT_MAX_YES]],
        "grey": list(dict.fromkeys(grey))[:TT_MAX_GREY],
        "mentions": len({p for v in hits.values() for p in v}),
    }


def company_teams(bd: Board, labels: Labels) -> dict[str, Any]:
    jobs = {str(j.get("id")): j for j in bd.jobs}
    labelled = [p for p in jobs if (bd.rid, p) in labels.teams]
    mentions = [(p, n) for p in labelled for n in labels.teams[(bd.rid, p)]]
    name = bd.entity["name"]
    teams = merge_teams(mentions, name)
    small = [t for t in teams.values() if len(t.hiring_posts) < TEAM_MIN_HIRING_POSTS]
    qualifying = merge_similar(
        [t for t in teams.values() if len(t.hiring_posts) >= TEAM_MIN_HIRING_POSTS],
        name,
    )
    kept, dropped = [], {}
    for t in qualifying:
        why = team_drop_reason(
            t,
            name,
            bd.entity["domain"],
            [jobs[p].get("location") or "" for p in t.hiring_posts],
            len(labelled),
            labels.geo,
        )
        if why:
            dropped[t.key] = why
        else:
            kept.append(t)
    return {
        "labelled": labelled,
        "qualifying": qualifying,
        "kept": kept,
        "dropped": dropped,
        "small": small,
    }


def team_tech_candidates(
    boards: list[Board],
    labels: Labels,
    excl: Exclusion,
    stats: Counter,
    products: Iterable[str] | None = None,
) -> list[Candidate]:
    catalog = {t: TECH_ALIASES[t] for t in (products or TECH_ALIASES)}
    matchers = {t: tech_matcher(t, a) for t, a in catalog.items()}
    out = []
    for bd in boards:
        _LOWER.clear()
        ct = company_teams(bd, labels)
        if len(ct["kept"]) < TT_MIN_COMPANY_TEAMS:
            continue
        stats["companies with >= 2 kept teams"] += 1
        name = bd.entity["name"]
        post_text = {str(j.get("id")): f"{j.get('title') or ''}\n{j.get('text') or ''}" for j in bd.jobs}
        other = [
            (t.name, t.hiring_posts)
            for t in ct["small"] + [t for t in ct["qualifying"] if t.key in ct["dropped"]]
            if not personal(t, name)
        ]
        for tech in catalog:
            if set(normalize_name(tech).split()) <= set(normalize_name(name).split()):
                continue
            g = team_tech_gold(ct["kept"], other, post_text, matchers[tech])
            if g["mentions"] == 0 or len(g["yes"]) < TT_MIN_YES_TEAMS:
                continue
            stats["pairs with >= 2 yes teams"] += 1
            if boilerplate_share(bd.jobs, tech) >= BOILERPLATE_SHARE:
                stats["pairs dropped: boilerplate"] += 1
                continue
            stats["pairs after boilerplate drop"] += 1
            if excl.tt_used(bd.keys(), tech):
                stats["pairs dropped: asked in a published or pool row"] += 1
                continue
            gold = {
                "company": name,
                "tech": tech,
                "snapshot_date": bd.rec["snapshot_date"],
                "yes": [{"name": y["name"], "aliases": y["aliases"], "posts": y["posts"]} for y in g["yes"]],
                "grey": [{"name": n, "aliases": []} for n in g["grey"]],
            }
            out.append(
                Candidate(
                    "team_tech", gold, [name], [bd.entity["domain"]], [bd.rid],
                    [not bd.keys() & excl.companies], [bool(bd.keys() & excl.train_companies)], tech,
                )
            )  # fmt: skip
    stats["candidate tasks"] = len(out)
    return out


# ---------------------------------------------------------------------------
# Selection and rows
# ---------------------------------------------------------------------------


def order_candidates(cands: list[Candidate], seed: int) -> list[Candidate]:
    """Seeded order: tasks whose companies no published row names first, then fewer tasks per company and product."""
    rnd = random.Random(seed)
    cands = list(cands)
    rnd.shuffle(cands)
    cands.sort(key=lambda c: not all(c.unseen))
    if cands and cands[0].family == "team_tech":
        per_company: Counter = Counter()
        rank = {}
        for c in cands:
            rank[id(c)] = per_company[c.rids[0]]
            per_company[c.rids[0]] += 1
        cands.sort(key=lambda c: (not all(c.unseen), rank[id(c)]))
    return cands


def build_rows(
    cands: list[Candidate],
    n: int,
    main_doms: dict[str, set[str]],
    start: int = 1,
    max_per_product: int = TT_TECH_CAP,
) -> tuple[list[dict], list[dict]]:
    rows, meta = [], []
    per_tech: Counter = Counter()
    i = start
    for c in cands:
        if len(rows) >= n:
            break
        if c.family == "team_tech" and per_tech[c.tech] >= max_per_product:
            continue
        task_id = f"{PREFIX[c.family]}-{i:04d}"
        doms = [shown_domain(nm, d, main_doms) for nm, d in zip(c.names, c.domains, strict=True)]
        as_of = c.gold["snapshot_date"]
        if c.family == "hiring_rank_range":
            prompt = hiring_prompt(task_id, c.gold["function"], c.names, doms, as_of)
        else:
            prompt = team_tech_prompt(task_id, c.names[0], doms[0], c.tech, as_of)
        if banned_hits(prompt, [*c.names, *[d for d in doms if d], c.tech]):
            continue
        per_tech[c.tech] += 1
        i += 1
        rows.append(
            {
                "prompt": prompt,
                "answer": json.dumps(c.gold, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
                "family": c.family,
                "task_id": task_id,
                "grading_rule": GRADING_RULE[c.family],
                "answer_format_block": ANSWER_FORMAT_BLOCK[c.family],
                "job_board_function_filter": FUNCTION_FILTER[c.family],
            }
        )
        meta.append(
            {"task_id": task_id, "family": c.family, "record_ids": c.rids, "companies": c.names,
             "domains": c.domains, "function": c.gold.get("function", ""), "tech": c.tech,
             "unseen": c.unseen, "in_published_train": c.in_train}
        )  # fmt: skip
    return rows, meta


def pool_rows(pool: Path | None, family: str, seed: int, offset: int) -> list[dict[str, Any]]:
    if pool is None:
        return []
    rows = [r for r in read_task_files(pool) if r.get("family") == family]
    rows.sort(key=lambda r: str(r["task_id"]))
    random.Random(seed).shuffle(rows)
    return [{k: ("" if r.get(k) is None else str(r.get(k))) for k in COLUMNS} for r in rows[offset:]]


def write_out(path: Path, rows: list[dict[str, Any]]) -> None:
    """Parquet with the published test split's columns, all plain ``string``, or CSV."""
    df = pd.DataFrame(rows, columns=list(COLUMNS)).astype(str)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        schema = pa.schema([(c, pa.string()) for c in COLUMNS])
        pq.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False), path)
    else:
        df.to_csv(path, index=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--family", required=True, choices=[*NEW_FAMILIES, *POOL_ONLY_FAMILIES], help="task family to write"
    )
    ap.add_argument("--n", type=int, required=True, help="rows to write")
    ap.add_argument("--seed", type=int, default=0, help="orders the pool and the new tasks")
    ap.add_argument("--out", type=Path, required=True, help="a .parquet or .csv path")
    ap.add_argument("--pool", default=POOL, help="held-back pool: a directory or file of rows, or repo:config")
    ap.add_argument("--skip-pool", action="store_true", help="build new tasks only (pool rows still count as asked)")
    ap.add_argument("--offset", type=int, default=0, help="pool rows of the family already handed out")
    ap.add_argument("--boards", default=BOARDS, help="frozen boards: a directory of <record_id>.json.gz, or repo")
    ap.add_argument("--labels", default=LABELS, help="a directory with function_labels.parquet, or repo:folder")
    ap.add_argument(
        "--exclude",
        action="append",
        help="published rows to avoid: a directory, file or repo:config; repeatable; replaces the default three",
    )
    ap.add_argument("--start", type=int, default=1, help="first number of the new task ids")
    ap.add_argument(
        "--max-per-product", type=int, default=TT_TECH_CAP, help="team tech tasks per product (published cap 25)"
    )
    args = ap.parse_args(argv)
    if args.n < 1:
        raise SystemExit("--n must be at least 1")
    if args.out.suffix not in (".parquet", ".csv"):
        raise SystemExit("--out must end in .parquet or .csv")

    pool = resolve(args.pool)
    available = pool_rows(pool, args.family, args.seed, args.offset)
    rows = [] if args.skip_pool else available[: args.n]
    from_pool = len(rows)
    if len(rows) >= args.n or args.family in POOL_ONLY_FAMILIES:
        write_out(args.out, rows)
        note = ""
        if len(rows) < args.n:
            note = f"; {args.family} cannot be generated past the pool, so this stops at {len(rows)} of {args.n}"
        print(
            f"{args.family}: {from_pool} from the pool ({len(available)} available), 0 generated, "
            f"{len(rows)} written to {args.out}{note}"
        )
        return 0

    excl = Exclusion()
    for src in args.exclude or PUBLISHED:
        found = resolve(src)
        if not found.exists():
            print(f"warning: {src} has no rows; not excluded", file=sys.stderr)
            continue
        for r in read_task_files(found):
            excl.add(r, is_train=Path(r["_file"]).name.startswith("train"))
    for r in read_task_files(pool):
        excl.add(r)
    labels = load_labels(resolve(args.labels))
    stats: Counter = Counter()
    boards = select_boards(load_boards(resolve(args.boards, "*.json.gz")), labels.fn_a, stats)
    if args.family == "hiring_rank_range":
        cands = hiring_candidates(boards, labels, excl, stats)
    else:
        cands = team_tech_candidates(boards, labels, excl, stats)
    asked = args.n - len(rows)
    new, meta = build_rows(
        order_candidates(cands, args.seed), asked, main_domains(boards), args.start, args.max_per_product
    )
    rows += new
    print(json.dumps(dict(stats)), file=sys.stderr)
    write_out(args.out, rows)
    with open(args.out.with_suffix(".meta.jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(m, ensure_ascii=False) + "\n" for m in meta)
    short = f"; only {len(new)} new tasks qualified" if len(new) < asked else ""
    print(
        f"{args.family}: {from_pool} from the pool ({len(available)} available), {len(new)} generated, "
        f"{len(rows)} written to {args.out}{short}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
