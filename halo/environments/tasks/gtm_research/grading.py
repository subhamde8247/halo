"""Port of gtm_bench's grader: pull the final JSON answer out of a reply (:func:`parse_answer`) and score it against
the row's gold in ``[0, 1]``, or ``[-1, 1]`` under a signed rule (:func:`grade`). Each grading rule is one function plus
one :data:`GRADING_RULES` entry, keyed by the task family or a row's own ``grading_rule``. Standard library only."""

import difflib
import functools
import json
import math
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit

FUZZY_THRESHOLD = 0.85
AMOUNT_TOLERANCE = 0.10
EMPLOYEES_FULL_TOLERANCE = 0.10
EMPLOYEES_HALF_TOLERANCE = 0.25
MNA_DATE_DAYS = 7
HIRING_BUCKETS = ("0", "1-4", "5-14", "15-49", "50+")


@dataclass
class GradeResult:
    score: float
    breakdown: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


_CLOSERS = {"{": "}", "[": "]"}
_MAX_REPAIR_CUTS = 50


def _json_objects_at(text: str) -> list[tuple[int, dict[str, Any]]]:
    """(start, object) for every top-level JSON object in `text`, in order.

    When an outer object fails to parse, objects nested inside it are found
    instead, so callers must not assume each one is outermost.
    """
    decoder = json.JSONDecoder()
    found: list[tuple[int, dict[str, Any]]] = []
    i = 0
    while True:
        start = text.find("{", i)
        if start < 0:
            return found
        try:
            obj, end = decoder.raw_decode(text, start)
        except ValueError:
            i = start + 1
            continue
        if isinstance(obj, dict):
            found.append((start, obj))
        i = end


def _repair_truncated(text: str) -> tuple[int, dict[str, Any]] | None:
    """Close the last unterminated top-level object in `text`, if there is one.

    Repair is conservative: close an open string, then the open arrays and
    objects in order. If that does not parse (the text stopped after a key or
    a colon), cut back to the last comma and try again.
    """
    stack: list[str] = []
    start = -1
    in_string = escape = False
    # (position just before a comma, open brackets there) to cut back to.
    cuts: list[tuple[int, tuple[str, ...]]] = []
    for i, ch in enumerate(text):
        if not stack:
            if ch == "{":
                stack, start, cuts = ["{"], i, []
            continue
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in _CLOSERS:
            stack.append(ch)
        elif ch in "}]":
            stack.pop()
        elif ch == ",":
            cuts.append((i, tuple(stack)))
    if not stack:
        return None
    body = text[start:]
    if in_string:
        body = body.removesuffix("\\")
        attempts = [body + '"' + "".join(_CLOSERS[c] for c in reversed(stack))]
    else:
        body = re.sub(r"\s*(```)?\s*$", "", body)
        attempts = [body + "".join(_CLOSERS[c] for c in reversed(stack))]
    for pos, open_at in reversed(cuts[-_MAX_REPAIR_CUTS:]):
        attempts.append(text[start:pos] + "".join(_CLOSERS[c] for c in reversed(open_at)))
    for attempt in attempts:
        try:
            obj = json.loads(attempt)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return start, obj
    return None


def parse_answer(text: str | None, rule: str | None = None) -> tuple[dict[str, Any] | None, str | None]:
    """(answer, error) from the last JSON object in the reply; code fences are ignored and curly quotes straightened on
    a second attempt. With ``rule``, an object counts as an answer only if it has one of that rule's ``answer_keys``: a
    truncated outer object is repaired and preferred over the objects nested inside it, and an object without answer
    keys is returned only when no candidate has them."""
    if not text or not text.strip():
        return None, "empty reply"
    keys = GRADING_RULES[rule].answer_keys if rule in GRADING_RULES else None
    fallback: dict[str, Any] | None = None
    for candidate in (text, text.replace("“", '"').replace("”", '"')):
        found = _json_objects_at(candidate)
        if keys is None:
            if found:
                return found[-1][1], None
            continue
        repaired = _repair_truncated(candidate)
        if repaired is not None and keys & repaired[1].keys():
            # Objects that start inside the repaired one are its children.
            found = [f for f in found if f[0] < repaired[0]] + [repaired]
        keyed = [obj for _, obj in found if keys & obj.keys()]
        if keyed:
            return keyed[-1], None
        if found and fallback is None:
            fallback = found[-1][1]
    if fallback is not None:
        return fallback, None
    return None, "no JSON object found"


CITATION_KEYS = (
    "evidence_urls",
    "evidence_url",
    "example_urls",
    "source_urls",
    "source_url",
    "sources",
)


def cited_urls(answer: Any) -> list[str]:
    """Every URL under a citation key, at any depth.

    Covers evidence_urls as a list or a {company: [url]} dict, example_urls,
    source_urls, source_url, sources, and source_url inside list items such as
    mna_event acquisitions.
    """
    found: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, str):
            if value.strip().lower().startswith(("http://", "https://")) and value.strip() not in found:
                found.append(value.strip())
        elif isinstance(value, list):
            for v in value:
                collect(v)
        elif isinstance(value, dict):
            for v in value.values():
                collect(v)

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                if k in CITATION_KEYS:
                    collect(v)
                else:
                    walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk(answer)
    return found


_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "llc", "ltd", "limited", "plc",
    "gmbh", "co", "company", "sa", "ag", "nv", "bv", "srl", "spa", "pty", "lp", "llp",
    "the", "kk", "oy", "ab", "se",
}  # fmt: skip
# Trailing words that don't change which organisation a name refers to.
_GENERIC_TAIL = {
    "group", "holdings", "holding", "technologies", "technology", "systems", "international",
    "global", "labs", "laboratories", "software", "capital", "ventures", "venture", "partners", "management",
    "investments", "industries", "growth", "and", "platform", "services", "solutions",
}  # fmt: skip
# Tech names a model may give in a common alternative form; keys and values
# are normalised names.
_ALIASES = {
    "aws": "amazon web services",
    "gcp": "google cloud",
    "google cloud platform": "google cloud",
    "azure": "microsoft azure",
    "bigquery": "google bigquery",
    "redshift": "amazon redshift",
    "dynamics 365": "microsoft dynamics 365",
    "ms dynamics 365": "microsoft dynamics 365",
    "elastic": "elastic stack",
    "elk": "elastic stack",
    "elk stack": "elastic stack",
    "elasticsearch": "elastic stack",
    "elastic elk stack": "elastic stack",
    "synapse": "azure synapse",
    "azure synapse analytics": "azure synapse",
    "zoho": "zoho crm",
    "oci": "oracle cloud",
    "oracle cloud infrastructure": "oracle cloud",
}
# Shorter names job postings write for a gold technology, keyed by its normalised name; only team_tech's backing check
# reads them, so a reply's product names match as before in every rule. "Power BI" also matches "PowerBI". A vendor-free
# word too generic to name the product, such as a bare "BI", is never one.
_TEAM_TECH_SHORT_FORMS = {
    "apache kafka": ("Kafka",),
    "microsoft power bi": ("Power BI",),
}


def normalize_name(name: Any) -> str:
    if name is None:
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ")
    s = re.sub(r"\.(com|io|ai|net|org|de|pl)\b", " ", s)
    s = re.sub(r"\([^)]*\)", " ", s)
    s = s.replace(".", "")
    s = re.sub(r"[^a-z0-9+#]+", " ", s)
    tokens = [t for t in s.split() if t not in _SUFFIXES]
    while len(tokens) > 1 and tokens[-1] == "and":
        tokens.pop()
    out = " ".join(tokens)
    return _ALIASES.get(out, out)


def _same_name(na: str, nb: str) -> bool:
    """Two normalised names that differ only in spacing or a generic trailing word."""
    if not na or not nb:
        return False
    if na == nb or na.replace(" ", "") == nb.replace(" ", ""):
        return True
    ta, tb = na.split(), nb.split()
    shorter, longer = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    return longer[: len(shorter)] == shorter and all(t in _GENERIC_TAIL for t in longer[len(shorter) :])


def fuzzy_match(a: Any, b: Any) -> bool:
    na, nb = normalize_name(a), normalize_name(b)
    if not na or not nb:
        return False
    if _same_name(na, nb):
        return True
    return difflib.SequenceMatcher(None, na, nb).ratio() >= FUZZY_THRESHOLD


def _item_name(item: Any) -> str | None:
    """A list item's name: a string, or the "company"/"name" field of an object."""
    if isinstance(item, dict):
        item = item.get("company") or item.get("name")
    if item is None or not str(item).strip():
        return None
    return str(item).strip()


def _names(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        if value.strip().lower() in {"", "none", "n/a", "null", "unknown"}:
            return []
        value = value.split(",")
    if not isinstance(value, list):
        return []
    return [n for n in (_item_name(v) for v in value) if n]


def _in(name: str, names: list[str]) -> bool:
    return any(fuzzy_match(name, n) for n in names)


def to_yes_no(value: Any) -> str | None:
    """'yes', 'no', 'unknown', or None for a missing or unreadable value."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("yes", "y", "true"):
            return "yes"
        if v in ("no", "n", "false", "no_visible"):
            return "no"
        if v in ("unknown", "unclear", "not sure"):
            return "unknown"
    return None


def to_bool(value: Any) -> bool | None:
    yn = to_yes_no(value)
    return {"yes": True, "no": False}.get(yn) if yn else None


_MULTIPLIERS = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "mm": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
}


def to_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.lower().replace(",", "").replace("$", "").replace("usd", "").strip()
        s = s.lstrip("~").replace("approximately", "").replace("about", "").strip()
        match = re.match(r"^(\d+(?:\.\d+)?)\s*([a-z]+)?\b", s)
        if not match:
            return None
        number = float(match.group(1))
        unit = match.group(2)
        if unit and unit in _MULTIPLIERS:
            number *= _MULTIPLIERS[unit]
        return number
    return None


_MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "jan",
            "feb",
            "mar",
            "apr",
            "may",
            "jun",
            "jul",
            "aug",
            "sep",
            "oct",
            "nov",
            "dec",
        ],
        start=1,
    )
}


def to_date(value: Any) -> tuple[date, bool] | None:
    """Parse to (date, has_day). "2026-11" and "November 2026" give the 1st with has_day False."""
    if not isinstance(value, str) or not value.strip():
        return None
    s = value.strip().lower()
    match = re.match(r"^(\d{4})[-/.](\d{1,2})(?:[-/.](\d{1,2}))?", s)
    try:
        if match:
            day = match.group(3)
            return date(int(match.group(1)), int(match.group(2)), int(day or 1)), day is not None
        match = re.search(r"\b([a-z]{3})[a-z]*\.?\s+(?:(\d{1,2}),?\s+)?(\d{4})\b", s)
        if match and match.group(1) in _MONTHS:
            day = match.group(2)
            return date(int(match.group(3)), _MONTHS[match.group(1)], int(day or 1)), day is not None
    except ValueError:
        return None
    return None


def months_apart(a: date, b: date) -> int:
    return abs((a.year - b.year) * 12 + (a.month - b.month))


def normalize_stage(value: Any) -> str:
    if value is None:
        return ""
    s = str(value).lower().replace("-", " ").replace("_", " ")
    s = re.sub(r"\b(round|funding|financing|investment)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^series\s+([a-z])\d*$", r"series \1", s)
    return "pre seed" if s.replace(" ", "") == "preseed" else s


def hiring_bucket(count: float) -> str:
    if count <= 0:
        return "0"
    if count < 5:
        return "1-4"
    if count < 15:
        return "5-14"
    if count < 50:
        return "15-49"
    return "50+"


def _weighted(parts: dict[str, dict[str, Any]], weights: dict[str, float]) -> float:
    """Weighted sum of each part's credit (0..1), with weights rescaled over the parts present."""
    total = sum(weights[k] for k in parts)
    return sum(weights[k] * parts[k]["credit"] for k in parts) / total if total else 0.0


def _within(pred: float | None, gold: float, tol: float) -> bool:
    return pred is not None and gold > 0 and abs(pred - gold) / gold <= tol


def _grade_tech_presence(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    g_raw = str(gold.get("answer", "")).strip().lower()
    if g_raw not in ("yes", "no_visible", "no"):
        raise ValueError(f"tech_presence gold answer must be yes or no_visible, got {g_raw!r}")
    p = to_yes_no(pred.get("answer"))
    credits = {"yes": 1.0} if g_raw == "yes" else {"no": 1.0, "unknown": 0.5}
    score = credits.get(p or "", 0.0)
    detail: dict[str, Any] = {"predicted": pred.get("answer"), "gold": g_raw}
    if g_raw != "yes" and p == "yes" and cited_urls(pred):
        detail["manual_review"] = "agent cites evidence of use on a no_visible row; gold may be stale"
    return GradeResult(score, {"answer": detail})


def _f1_detail(pred: list[str], gold: list[str]) -> dict[str, Any]:
    deduped: list[str] = []
    for p in pred:
        if not _in(p, deduped):
            deduped.append(p)
    remaining = list(gold)
    tp, false_pos = 0, []
    for p in deduped:
        hit = next((g for g in remaining if fuzzy_match(p, g)), None)
        if hit is None:
            false_pos.append(p)
        else:
            remaining.remove(hit)
            tp += 1
    if not deduped and not gold:
        precision = recall = f1 = 1.0
    else:
        precision = tp / len(deduped) if deduped else 0.0
        recall = tp / len(gold) if gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "true_positives": tp,
        "false_positives": false_pos,
        "missed": remaining,
    }


def _grade_uses_f1(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    if "uses" not in gold:
        raise ValueError("gold has no 'uses' list")
    ambiguous = _names(gold.get("ambiguous"))
    if "uses" not in pred:
        return GradeResult(0.0, {"error": "reply has no 'uses'"}, "missing uses")
    p = [n for n in _names(pred.get("uses")) if not _in(n, ambiguous)]
    g = [n for n in _names(gold.get("uses")) if not _in(n, ambiguous)]
    detail = _f1_detail(p, g)
    detail["ignored_ambiguous"] = [n for n in _names(pred.get("uses")) if _in(n, ambiguous)]
    return GradeResult(detail["f1"], {"set": detail})


def _grade_subsidiary(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    if "uses" not in gold:
        raise ValueError("gold has no 'uses' list")
    ignored = _names(gold.get("ambiguous")) + _names(gold.get("unknown"))
    if "uses" not in pred:
        return GradeResult(0.0, {"error": "reply has no 'uses'"}, "missing uses")
    p_all = _names(pred.get("uses"))
    p = [n for n in p_all if not _in(n, ignored)]
    g = _names(gold.get("uses"))
    detail = _f1_detail(p, g)
    detail["ignored_ambiguous_or_unknown"] = [n for n in p_all if _in(n, ignored)]
    recall = detail["recall"] if g else 1.0
    return GradeResult(recall, {"set": detail, "scored_on": "recall"})


def _grade_hiring(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    g_hiring = to_yes_no(gold.get("hiring"))
    if g_hiring not in ("yes", "no"):
        raise ValueError("hiring_signal gold needs hiring yes/no")
    g_bucket = str(gold.get("count_bucket") or "") or hiring_bucket(to_number(gold.get("count")) or 0)
    if g_bucket not in HIRING_BUCKETS:
        raise ValueError(f"unknown count_bucket {g_bucket!r}")
    p_hiring = to_yes_no(pred.get("hiring"))
    p_count = to_number(pred.get("approx_count"))
    if p_count is None and p_hiring == "no":
        p_count = 0.0
    hiring_credit = 0.6 if p_hiring == g_hiring else 0.0
    count_credit = 0.0
    p_bucket = hiring_bucket(p_count) if p_count is not None else None
    if p_bucket is not None:
        gap = abs(HIRING_BUCKETS.index(p_bucket) - HIRING_BUCKETS.index(g_bucket))
        count_credit = {0: 0.4, 1: 0.2}.get(gap, 0.0)
    return GradeResult(
        hiring_credit + count_credit,
        {
            "hiring": {
                "score": hiring_credit,
                "predicted": pred.get("hiring"),
                "gold": g_hiring,
            },
            "count": {
                "score": count_credit,
                "predicted": p_count,
                "predicted_bucket": p_bucket,
                "gold": gold.get("count"),
                "gold_bucket": g_bucket,
            },
        },
    )


_FUNDING_WEIGHTS = {"stage": 0.3, "amount": 0.3, "month": 0.2, "lead_investor": 0.2}


def _grade_funding(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    parts: dict[str, dict[str, Any]] = {}
    if gold.get("stage"):
        ok = bool(pred.get("stage")) and normalize_stage(pred.get("stage")) == normalize_stage(gold["stage"])
        parts["stage"] = {
            "credit": float(ok),
            "predicted": pred.get("stage"),
            "gold": gold["stage"],
        }
    g_amount = to_number(gold.get("amount_usd"))
    if g_amount:
        p_amount = to_number(pred.get("amount_usd"))
        parts["amount"] = {
            "credit": float(_within(p_amount, g_amount, AMOUNT_TOLERANCE)),
            "predicted": p_amount,
            "gold": g_amount,
        }
    g_month = to_date(gold.get("announced"))
    if g_month:
        p_month = to_date(pred.get("announced"))
        gap = months_apart(p_month[0], g_month[0]) if p_month else None
        parts["month"] = {
            "credit": {0: 1.0, 1: 0.5}.get(gap, 0.0) if gap is not None else 0.0,
            "predicted": pred.get("announced"),
            "gold": gold.get("announced"),
        }
    g_leads = _names(gold.get("lead_investors"))
    if g_leads:
        p_leads = _names(pred.get("lead_investors"))
        ok = any(_in(g, p_leads) for g in g_leads)
        parts["lead_investor"] = {
            "credit": float(ok),
            "predicted": p_leads,
            "gold": g_leads,
        }
    if not parts:
        raise ValueError("funding gold has no scorable fields")
    return GradeResult(_weighted(parts, _FUNDING_WEIGHTS), {"weights": _FUNDING_WEIGHTS, **parts})


_MNA_WEIGHTS = {"acquirer": 0.6, "date": 0.3, "value": 0.1}


def _grade_mna(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    if "acquisitions" in gold:
        g = _names(gold.get("acquisitions"))
        if not isinstance(pred.get("acquisitions"), list):
            return GradeResult(
                0.0,
                {"error": "reply has no 'acquisitions' list"},
                "missing acquisitions",
            )
        p = _names(pred.get("acquisitions"))
        found = [n for n in g if _in(n, p)]
        extras = [n for n in p if not _in(n, g)]
        recall = len(found) / len(g) if g else 1.0
        return GradeResult(
            recall,
            {
                "recall": recall,
                "found": found,
                "missed": [n for n in g if n not in found],
                "extras_for_review": extras,
            },
        )
    if "acquirer" not in gold:
        raise ValueError("mna gold needs 'acquirer' or 'acquisitions'")
    g_acq, p_acq = gold.get("acquirer"), pred.get("acquirer")
    if g_acq is None:
        none_said = not _names([p_acq] if p_acq is not None else [])
        return GradeResult(
            float(none_said),
            {
                "acquirer": {
                    "credit": float(none_said),
                    "predicted": p_acq,
                    "gold": None,
                }
            },
        )
    parts: dict[str, dict[str, Any]] = {
        "acquirer": {
            "credit": float(bool(p_acq) and fuzzy_match(p_acq, g_acq)),
            "predicted": p_acq,
            "gold": g_acq,
        }
    }
    g_date = to_date(gold.get("announced"))
    if g_date:
        p_date = to_date(pred.get("announced"))
        ok = p_date is not None and p_date[1] and abs((p_date[0] - g_date[0]).days) <= MNA_DATE_DAYS
        parts["date"] = {
            "credit": float(ok),
            "predicted": pred.get("announced"),
            "gold": gold.get("announced"),
        }
    g_value = to_number(gold.get("deal_value_usd"))
    if g_value:
        p_value = to_number(pred.get("deal_value_usd"))
        parts["value"] = {
            "credit": float(_within(p_value, g_value, AMOUNT_TOLERANCE)),
            "predicted": p_value,
            "gold": g_value,
        }
    return GradeResult(_weighted(parts, _MNA_WEIGHTS), {"weights": _MNA_WEIGHTS, **parts})


def _grade_firmographic(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    g_emp = to_number(gold.get("employees"))
    g_hq = gold.get("hq")
    if not g_emp or not g_hq:
        raise ValueError("firmographic gold needs employees and hq")
    p_emp = to_number(pred.get("employees"))
    emp_credit = (
        0.6
        if _within(p_emp, g_emp, EMPLOYEES_FULL_TOLERANCE)
        else 0.3
        if _within(p_emp, g_emp, EMPLOYEES_HALF_TOLERANCE)
        else 0.0
    )
    g_city = str(g_hq).split(",")[0].strip()
    p_city_raw = pred.get("hq_city")
    p_city = str(p_city_raw).split(",")[0].strip() if p_city_raw else ""
    city_credit = 0.4 if p_city and fuzzy_match(p_city, g_city) else 0.0
    return GradeResult(
        emp_credit + city_credit,
        {
            "employees": {
                "score": emp_credit,
                "predicted": p_emp,
                "gold": g_emp,
                "gold_as_of": gold.get("as_of"),
                "predicted_as_of": pred.get("as_of"),
            },
            "hq_city": {"score": city_credit, "predicted": p_city_raw, "gold": g_city},
            "hq_country_unscored": {
                "predicted": pred.get("hq_country"),
                "gold": str(g_hq).split(",")[-1].strip(),
            },
        },
    )


def _grade_parent(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    g_sub = to_bool(gold.get("is_subsidiary"))
    if g_sub is None:
        raise ValueError("corporate_parent gold needs is_subsidiary")
    p_sub = to_bool(pred.get("is_subsidiary"))
    if not g_sub:
        ok = p_sub is False
        return GradeResult(
            float(ok),
            {
                "is_subsidiary": {
                    "score": float(ok),
                    "predicted": pred.get("is_subsidiary"),
                    "gold": False,
                }
            },
        )
    g_parent, g_ult = gold.get("parent"), gold.get("ultimate_parent")
    p_parent, p_ult = pred.get("parent"), pred.get("ultimate_parent")
    sub_score = 0.5 if p_sub is True else 0.0
    if p_parent and g_parent and fuzzy_match(p_parent, g_parent):
        parent_score = 0.3
    elif p_parent and g_ult and fuzzy_match(p_parent, g_ult):
        parent_score = 0.15
    else:
        parent_score = 0.0
    ult_score = 0.2 if p_ult and g_ult and fuzzy_match(p_ult, g_ult) else 0.0
    return GradeResult(
        sub_score + parent_score + ult_score,
        {
            "is_subsidiary": {
                "score": sub_score,
                "predicted": pred.get("is_subsidiary"),
                "gold": True,
            },
            "parent": {"score": parent_score, "predicted": p_parent, "gold": g_parent},
            "ultimate_parent": {"score": ult_score, "predicted": p_ult, "gold": g_ult},
        },
    )


def log2_score(pred: float | None, gold: float | None) -> float:
    """max(0, 1 - |log2(pred/gold)|); 0 when either side is missing or not positive."""
    if pred is None or gold is None or pred <= 0 or gold <= 0:
        return 0.0
    return max(0.0, 1.0 - abs(math.log2(pred / gold)))


def _matched_count(counts: Any, name: str) -> float | None:
    """The reply's count for `name`, matching keys by company name."""
    if not isinstance(counts, dict):
        return None
    for key, value in counts.items():
        if fuzzy_match(key, name):
            return to_number(value)
    return None


def _grade_people(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    if "counts" in gold:
        g_counts = gold["counts"]
        g_larger = gold.get("larger")
        if not isinstance(g_counts, dict) or not g_counts or not g_larger:
            raise ValueError("people_count comparison gold needs larger and counts")
        p_larger = pred.get("larger")
        larger_credit = 0.5 if p_larger and fuzzy_match(p_larger, g_larger) else 0.0
        per_company = {}
        for name, g in g_counts.items():
            p = _matched_count(pred.get("counts"), name)
            per_company[name] = {
                "score": log2_score(p, to_number(g)),
                "predicted": p,
                "gold": g,
            }
        count_credit = 0.5 * sum(v["score"] for v in per_company.values()) / len(per_company)
        return GradeResult(
            larger_credit + count_credit,
            {
                "larger": {
                    "score": larger_credit,
                    "predicted": p_larger,
                    "gold": g_larger,
                },
                "counts": per_company,
            },
        )
    g = to_number(gold.get("count"))
    if not g or g <= 0:
        raise ValueError("people_count gold needs a positive count")
    p = to_number(pred.get("count"))
    score = log2_score(p, g)
    return GradeResult(score, {"count": {"score": score, "predicted": p, "gold": g}})


V2_UNKNOWN_ON_NO = 0.3
SUBSIDIARY_V2_MAX_LISTED = 40
TEAM_MAX_LISTED = 8
TEAM_SIMILARITY = 0.8
HIRING_RANK_MIN_GAP = 1.25
HIRING_RANK_ORDER_WEIGHT = 0.7
# Values of grade's hiring_order_gate, which picks how the rules in HIRING_GATED_RULES score order. "off" is the rules
# as gtm_bench grades them. "near" is a training-time variant: right order with counts far from gold had earned about
# 0.8, so under "near" a pair earns order credit only when both companies' counts are near gold.
HIRING_ORDER_GATES = ("off", "near")
# Count credit of at least 0.5: within sqrt(2), about 1.41x, of gold or of the nearer end of the accepted range.
# grade's hiring_near_credit overrides it per run.
HIRING_RANK_NEAR_CREDIT = 0.5
FUNDING_SCREEN_MAX_LISTED = 30
FUNDING_SCREEN_TOLERANCE = 0.15
MNA_SCREEN_MAX_LISTED = 20
# Trailing words that name the kind of unit, not which one.
_TEAM_TAIL = {
    "team", "tribe", "squad", "organization", "organisation", "division",
    "department", "unit", "function", "office", "group",
}  # fmt: skip
# Words that don't count toward a team segment's two meaningful tokens.
_TEAM_STOP = {"and", "of", "the", "for", "in", "at", "to", "on"}
# Separators between a team's parent unit and sub-unit, as in
# "Growth Alliance – Analytics Engineering" or "IT / Data".
_TEAM_SPLIT = re.compile(r"\s+[–—-]\s+|/|:")
_PARENS = re.compile(r"\(([^)]*)\)")
# Trailing words a prediction may add to a one-word company name
# ("Xona Space Systems" for "Xona").
_LEADING_GENERIC = _GENERIC_TAIL | {"space", "ai"}


def _entity_names(entity: Any) -> list[str]:
    """A gold entity's name, aliases and domain; a bare string is its own name."""
    if isinstance(entity, str):
        return [entity] if entity.strip() else []
    if not isinstance(entity, dict):
        return []
    names = [entity.get("name") or entity.get("company")]
    aliases = entity.get("aliases") or []
    names += aliases if isinstance(aliases, list) else [aliases]
    names.append(entity.get("domain"))
    return [str(n).strip() for n in names if n and str(n).strip()]


def _entity_label(entity: Any) -> str:
    return _entity_names(entity)[0] if _entity_names(entity) else ""


def _paren_aliases(name: str) -> list[str]:
    """`name` plus each parenthesised part of it, which normalize_name drops."""
    return [name] + [m.strip() for m in _PARENS.findall(name) if m.strip()]


def _contains_run(tokens: list[str], run: list[str]) -> bool:
    n = len(run)
    return any(tokens[k : k + n] == run for k in range(len(tokens) - n + 1))


def _loose_entity_match(pred: str, gold: str) -> bool:
    """A prediction that names the gold entity plus extra words.

    A gold name of 2+ tokens matches when it appears as a contiguous run
    ("Microsoft Dynamics 365 Customer Service"). A one-token gold name of 4+
    characters matches a prediction that starts with it and adds only generic
    words ("Xona Space Systems"); "Apple Bank" does not match "Apple".
    """
    pt, gt = normalize_name(pred).split(), normalize_name(gold).split()
    if not pt or not gt or len(pt) <= len(gt):
        return False
    if len(gt) >= 2:
        return _contains_run(pt, gt)
    return len(gt[0]) >= 4 and pt[0] == gt[0] and all(t in _LEADING_GENERIC for t in pt[1:])


def _entity_tier(name: str, entity: Any) -> int | None:
    """How well `name` matches a gold entity: 0 exact, 1 fuzzy, 2 loose, None no match."""
    names = _entity_names(entity)
    if not names:
        return None
    norm = normalize_name(name)
    if norm and any(normalize_name(n) == norm for n in names):
        return 0
    if any(fuzzy_match(name, n) for n in names):
        return 1
    # A parenthesised part must name the entity outright: "Robert Bosch GmbH
    # (Bosch Group)" is not "bsh-group" by spelling distance.
    parens = _paren_aliases(name)[1:]
    if any(_same_name(normalize_name(p), normalize_name(n)) for p in parens for n in names):
        return 1
    if any(_loose_entity_match(p, names[0]) for p in [name, *parens]):
        return 2
    return None


def _entity_match(name: str, entity: Any) -> bool:
    return _entity_tier(name, entity) is not None


def _singular(token: str) -> str:
    if len(token) > 3 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _team_tokens(name: Any, company: str = "") -> list[str]:
    tokens = normalize_name(name).split()
    company_tokens = normalize_name(company).split() if company else []
    if company_tokens and len(tokens) > len(company_tokens):
        n = len(company_tokens)
        for k in range(len(tokens) - n + 1):
            if tokens[k : k + n] == company_tokens:
                tokens = tokens[:k] + tokens[k + n :]
                break
    tokens = [_singular(t) for t in tokens]
    while len(tokens) > 1 and tokens[-1] in _TEAM_TAIL:
        tokens.pop()
    return tokens


def normalize_team(name: Any, company: str = "") -> str:
    return " ".join(_team_tokens(name, company))


def token_set_similarity(a: str, b: str) -> float:
    """Order-insensitive similarity of two names in [0, 1], on difflib."""
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    # Compare the full sorted token strings. A subset shortcut would score
    # "engineering" as a full match for "data engineering".
    sa, sb = " ".join(sorted(ta)), " ".join(sorted(tb))
    return difflib.SequenceMatcher(None, sa, sb).ratio()


def _team_forms(name: str, company: str) -> tuple[list[str], list[str]]:
    """(whole names, segments) of a team name.

    Whole names are the name itself and each parenthesised part
    ("GTB" in "Global Transaction Banking (GTB)"). Segments are the parts
    of the name outside parentheses between separators such as " – " and
    "/"; a word left after a closing parenthesis is not a segment of its own.
    """
    wholes = [normalize_team(n, company) for n in _paren_aliases(name)]
    outside = _PARENS.sub(" ", name)
    segments = [normalize_team(seg, company) for seg in _TEAM_SPLIT.split(outside)]
    return [w for w in wholes if w], [s for s in segments if s]


def _meaningful(form: str) -> int:
    return sum(1 for t in form.split() if t not in _TEAM_STOP)


def _team_tier(name: str, entity: Any, company: str = "") -> int | None:
    """How well a predicted team name matches a gold team: 0 whole name, 1 segment, 2 similar."""
    p_wholes, p_segs = _team_forms(name, company)
    best = None
    for n in _entity_names(entity):
        g_wholes, g_segs = _team_forms(n, company)
        for a in p_wholes + p_segs:
            for b in g_wholes + g_segs:
                both_whole = a in p_wholes and b in g_wholes
                long_enough = min(_meaningful(a), _meaningful(b)) >= 2
                if a == b and (both_whole or long_enough or b in g_wholes):
                    tier = 0 if both_whole else 1
                elif long_enough and token_set_similarity(a, b) >= TEAM_SIMILARITY:
                    tier = 2
                else:
                    continue
                best = tier if best is None else min(best, tier)
    return best


def _team_match(name: str, entity: Any, company: str = "") -> bool:
    return _team_tier(name, entity, company) is not None


# --- team_tech_norm: normalised team names ----------------------------------
# Words that name the kind of unit, not which one, in the languages job posts
# use. Stripped from either end of a name while something is left.
_NORM_UNIT = frozenset(
    {
        "team", "group", "department", "dept", "division", "div", "org", "organization", "organisation",
        "unit", "bu", "squad", "tribe", "crew", "pod", "guild", "chapter", "function", "office", "practice",
        "equipe", "equipo", "equipa", "squadra", "abteilung", "bereich", "gruppe", "groupe", "grupo", "gruppo",
        "afdeling", "avdelning", "avdeling", "zespol", "dzial", "departement", "departamento", "dipartimento",
        "divisione",
    }
)  # fmt: skip
# Connectives dropped everywhere ("Research and Development", "équipe de ...").
_NORM_STOP = frozenset(
    {"and", "of", "the", "for", "et", "und", "de", "du", "des", "del", "der", "die", "das", "fur", "di", "en"}
)  # fmt: skip
# Words that name a job family, a discipline or a generic quality rather than a
# particular team. A name made only of these (plus unit words, connectives and
# broad scope words) is generic.
_NORM_GENERIC = frozenset(
    {
        "data", "science", "engineering", "engineer", "software", "sales", "marketing", "it", "technology",
        "tech", "finance", "financial", "operations", "ops", "product", "analytics", "digital", "information",
        "business", "research", "development", "hr", "human", "resources", "people", "legal", "customer",
        "success", "support", "services", "enterprise", "corporate", "management", "platform", "solutions",
        "systems", "security", "infrastructure", "cloud", "commercial", "strategy", "innovation", "design",
        "quality", "supply", "chain", "manufacturing", "core", "central", "shared", "intelligence", "ai", "ml",
        "machine", "learning", "insights", "reporting", "bi", "devops", "sre", "applications", "application", "web",
        "mobile", "backend", "frontend", "growth", "revenue", "accounting", "audit", "risk", "compliance",
        "procurement", "logistics", "administration", "admin", "communications", "general", "other",
        "global", "worldwide", "international", "intl", "regional", "local", "new", "all", "gtm", "cx", "ux",
        "qa", "pm", "bd", "rd", "lead", "senior", "junior", "domestic",
    }
)  # fmt: skip
# Named regions. A region word may be absent on one side ("Payments" vs
# "Payments EMEA"); it also anchors a name made of job-family words ("AMER Sales").
_NORM_REGION = frozenset(
    {
        "emea", "amer", "americas", "america", "apac", "apj", "latam", "noram", "nam", "na", "emena", "mena",
        "anz", "dach", "nordics", "nordic", "benelux", "cee", "eu", "europe", "uk", "us", "usa", "asia",
        "pacific", "latin", "north", "south", "east", "west",
    }
)  # fmt: skip
_NORM_BRACKET = re.compile(r"[(\[{]([^)\]}]*)[)\]}]")
# Between a team's parent unit and sub-unit, or a team and its qualifier:
# "Engineering / Platform", "Sales - EMEA", "Payments, Risk", "Ops | Data".
_NORM_SPLIT = re.compile(r"\s+[-–—]\s+|[/:|,;>]|\s[–—]|[–—]\s")
_NORM_APOSTROPHE_S = re.compile(r"['’ʼ`´]s\b")
TEAM_NORM_MAX_EXTRA = 2


def _fold(text: str) -> str:
    """NFKC, accents stripped, casefolded."""
    s = unicodedata.normalize("NFKC", text)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return s.casefold()


def _norm_words(text: str) -> list[str]:
    """Folded, singular word tokens of `text`; "&" and a spaced "+" read as "and"."""
    s = _NORM_APOSTROPHE_S.sub("", _fold(text))
    s = s.replace("&", " and ")
    s = re.sub(r"\s\+\s", " and ", s)
    s = s.replace(".", "")
    return [_singular(t) for t in re.findall(r"[^\W_]+", s)]


_NORM_UNIT_S = frozenset(_singular(w) for w in _NORM_UNIT)
_NORM_STOP_S = frozenset(_singular(w) for w in _NORM_STOP)
_NORM_GENERIC_S = frozenset(_singular(w) for w in _NORM_GENERIC)
_NORM_REGION_S = frozenset(_singular(w) for w in _NORM_REGION)


def _strip_company(tokens: list[str], company: list[str]) -> list[str]:
    n = len(company)
    if not n or len(tokens) <= n:
        return tokens
    for k in range(len(tokens) - n + 1):
        if tokens[k : k + n] == company:
            return tokens[:k] + tokens[k + n :]
    return tokens


def _strip_units(tokens: list[str]) -> list[str]:
    """Drop unit words and connectives at either end while something is left,
    then connectives inside ("équipe de la Data" -> "data")."""
    t = list(tokens)
    edge = _NORM_UNIT_S | _NORM_STOP_S
    changed = True
    while changed:
        changed = False
        if len(t) > 2 and t[-2:] == ["business", "unit"]:
            t, changed = t[:-2], True
        if len(t) > 1 and t[-1] in edge:
            t, changed = t[:-1], True
        if len(t) > 1 and t[0] in edge:
            t, changed = t[1:], True
    inner = [w for w in t if w not in _NORM_STOP_S]
    return inner or t


def team_name_norm_tokens(piece: str, company: str = "") -> tuple[str, ...]:
    """A team name (or one part of it) as normalised tokens: folded, singular,
    without the company's own name, unit words at the ends or connectives."""
    tokens = _norm_words(piece)
    tokens = _strip_company(tokens, _norm_words(company) if company else [])
    return tuple(_strip_units(tokens))


def _specific(tokens: Any) -> bool:
    """Has a word that is not a job-family, region, unit or connective word."""
    return any(
        t not in _NORM_GENERIC_S
        and t not in _NORM_REGION_S
        and t not in _NORM_UNIT_S
        and t not in _NORM_STOP_S
        and not t.isdigit()
        and len(t) >= 2
        for t in tokens
    )


def _anchored(tokens: Any) -> bool:
    """Names something particular: a specific word or a named region."""
    return _specific(tokens) or any(t in _NORM_REGION_S for t in tokens)


def team_name_norm_forms(name: str, company: str = "") -> list[tuple[tuple[str, ...], bool]]:
    """(tokens, is_whole) for each form of a team name.

    Whole forms: the text outside brackets and the text outside and inside
    brackets together ("Enterprise Sales (AMER Team)" gives "enterprise sale"
    and "enterprise sale amer"). Fragments, not whole: each bracketed part
    ("amer"; whole when nothing is outside the brackets) and the parts of the
    outside text or of a bracketed part between separators, when there are 2
    or more.
    """
    text = str(name)
    opened = sum(text.count(c) for c in "([{")
    closed = sum(text.count(c) for c in ")]}")
    if opened > closed:
        text += ")" * (opened - closed)
    inner = [m for m in _NORM_BRACKET.findall(text) if m.strip()]
    outside = _NORM_BRACKET.sub(" ", text)
    forms: list[tuple[tuple[str, ...], bool]] = []

    def add(tokens: tuple[str, ...], whole: bool) -> None:
        if tokens and (tokens, whole) not in forms:
            forms.append((tokens, whole))

    out_tokens = team_name_norm_tokens(outside, company)
    add(out_tokens, True)
    for part in inner:
        add(team_name_norm_tokens(part, company), not out_tokens)
    if inner and out_tokens:
        both = list(out_tokens)
        for part in inner:
            both += [t for t in team_name_norm_tokens(part, company) if t not in both]
        add(tuple(both), True)
    for piece in [outside, *inner]:
        segments = [s for s in _NORM_SPLIT.split(piece) if s.strip()]
        if len(segments) > 1:
            for seg in segments:
                add(team_name_norm_tokens(seg, company), False)
    return forms


def _initials(tokens: tuple[str, ...]) -> str:
    return "".join(t[0] for t in tokens if t not in _NORM_STOP_S)


def _norm_form_tier(a: tuple[str, ...], a_whole: bool, b: tuple[str, ...], b_whole: bool) -> int | None:
    """3 same words, 4 same but for a region word or an acronym, 5 contained
    or similar; None no match. Symmetric in its two forms. A fragment (a
    bracketed part or a segment) on either side matches only at tiers 3 and 4:
    "Firefox (Gecko engine performance / data analysis)" must not take
    "Performance Team" through the one word its segment shares."""
    both_whole = a_whole and b_whole
    sa, sb = sorted(a), sorted(b)
    if sa == sb or "".join(a) == "".join(b):
        return 3 if both_whole or _specific(a) else None
    ra = [t for t in sa if t not in _NORM_REGION_S]
    rb = [t for t in sb if t not in _NORM_REGION_S]
    if ra and ra == rb and _specific(ra):
        return 4
    for short, long_ in ((a, b), (b, a)):
        if (
            len(short) == 1
            and 3 <= len(short[0]) <= 6
            and short[0].isalpha()
            and len(long_) >= 3
            and _initials(long_) == short[0]
        ):
            return 4
    if not both_whole:
        return None
    set_a, set_b = set(a), set(b)
    shared = set_a & set_b
    small, large = (set_a, set_b) if len(set_a) <= len(set_b) else (set_b, set_a)
    if (
        small <= large
        and len(large) - len(small) <= TEAM_NORM_MAX_EXTRA
        and ((len(small) >= 2 and _anchored(small)) or (len(small) == 1 and _specific(small) and len(min(small)) >= 3))
    ):
        return 5
    if (
        min(len(set_a), len(set_b)) >= 2
        and _anchored(shared)
        and token_set_similarity(" ".join(a), " ".join(b)) >= TEAM_SIMILARITY
    ):
        return 5
    return None


def team_name_norm_tier(name: str, entity: Any, company: str = "") -> int | None:
    """How well a listed team name matches a gold team (its name or an alias)
    after normalisation: 3 same words, 4 same but for a region word or an
    acronym, 5 contained or similar; None no match."""
    p_forms = team_name_norm_forms(name, company)
    best = None
    for n in _entity_names(entity):
        for a, a_whole in p_forms:
            for b, b_whole in team_name_norm_forms(n, company):
                tier = _norm_form_tier(a, a_whole, b, b_whole)
                if tier is not None and (best is None or tier < best):
                    best = tier
    return best


def _match_index(
    name: str,
    entities: list[Any],
    taken: set[int],
    tier: Any = _entity_tier,
) -> int | None:
    """Index of the best-matching entity not yet taken: exact names first, then looser matches."""
    best: tuple[int, int] | None = None
    for i, e in enumerate(entities):
        if i in taken:
            continue
        t = tier(name, e)
        if t is not None and (best is None or t < best[0]):
            best = (t, i)
    return best[1] if best else None


def _listed(pred: dict[str, Any], key: str) -> list[Any]:
    value = pred.get(key)
    return value if isinstance(value, list) else []


def _prf(tp: int, n_pred: int, n_gold: int) -> dict[str, float]:
    if n_pred == 0 and n_gold == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _grade_tech_presence_v2(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    g = to_yes_no(gold.get("label"))
    if g not in ("yes", "no"):
        raise ValueError(f"tech_presence_v2 gold label must be yes or no, got {gold.get('label')!r}")
    p = to_yes_no(pred.get("answer"))
    if p == g:
        score = 1.0
    elif g == "no" and p == "unknown":
        score = V2_UNKNOWN_ON_NO
    else:
        score = 0.0
    return GradeResult(score, {"answer": {"predicted": pred.get("answer"), "gold": g}})


def _grade_open_stack(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    if not isinstance(gold.get("yes"), list):
        raise ValueError("open_stack gold needs a 'yes' list")
    if not isinstance(pred.get("technologies"), list):
        return GradeResult(0.0, {"error": "reply has no 'technologies' list"}, "missing technologies")
    yes, grey = gold["yes"], gold.get("grey") or []
    members = gold.get("category_members") or []
    taken: set[int] = set()
    tp, false_pos, ignored_grey = [], [], []
    seen: list[str] = []
    for item in _listed(pred, "technologies"):
        name = _item_name(item)
        if not name or _in(name, seen):
            continue
        seen.append(name)
        i = _match_index(name, yes, taken)
        if i is not None:
            taken.add(i)
            tp.append(_entity_label(yes[i]))
        elif any(_entity_match(name, g) for g in grey) or any(_entity_match(name, yes[j]) for j in taken):
            ignored_grey.append(name)
        else:
            false_pos.append(name)
    stats = _prf(len(tp), len(tp) + len(false_pos), len(yes))
    return GradeResult(
        stats["f1"],
        {
            "set": {
                **stats,
                "true_positives": tp,
                "false_positives": false_pos,
                "false_positives_in_category": [n for n in false_pos if any(_entity_match(n, m) for m in members)],
                "ignored_grey_or_repeat": ignored_grey,
                "missed": [_entity_label(y) for i, y in enumerate(yes) if i not in taken],
            }
        },
    )


_LQ_LABELS = {
    "uses": "uses", "use": "uses", "yes": "uses", "true": "uses",
    "does_not_use": "does_not_use", "does not use": "does_not_use", "no": "does_not_use",
    "no_visible": "does_not_use", "not_used": "does_not_use", "false": "does_not_use",
    "unknown": "unknown", "unclear": "unknown", "null": "unknown", "none": "unknown",
}  # fmt: skip


def _lq_label(value: Any) -> str | None:
    if isinstance(value, bool):
        return "uses" if value else "does_not_use"
    if value is None:
        return "unknown"
    return _LQ_LABELS.get(str(value).strip().lower().replace("-", "_"))


def _grade_list_qualification_v2(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    companies = gold.get("companies")
    if not isinstance(companies, list):
        raise ValueError("list_qualification_v2 gold needs a 'companies' list")
    if not isinstance(pred.get("companies"), list):
        return GradeResult(0.0, {"error": "reply has no 'companies' list"}, "missing companies")
    labels: dict[int, str | None] = {}
    taken: set[int] = set()
    for item in _listed(pred, "companies"):
        name = _item_name(item)
        if not name:
            continue
        i = _match_index(name, companies, taken)
        if i is None:
            continue
        taken.add(i)
        labels[i] = _lq_label(item.get("label") if isinstance(item, dict) else None)
    per_company = []
    for i, g in enumerate(companies):
        g_label = str(g.get("label", "")).strip().lower()
        if g_label == "grey":
            continue
        if g_label not in ("uses", "does_not_use"):
            raise ValueError(f"list_qualification_v2 gold label {g_label!r}")
        p_label = labels.get(i, "missing")
        if p_label == g_label:
            credit = 1.0
        elif p_label in ("unknown", "missing") and g_label == "does_not_use":
            credit = V2_UNKNOWN_ON_NO
        else:
            credit = 0.0
        per_company.append(
            {
                "company": _entity_label(g),
                "gold": g_label,
                "predicted": p_label,
                "credit": credit,
            }
        )
    accuracy = sum(c["credit"] for c in per_company) / len(per_company) if per_company else 1.0
    by_label = {label: [c["credit"] for c in per_company if c["gold"] == label] for label in ("uses", "does_not_use")}
    if all(by_label.values()):
        # A constant answer is right on one class and wrong on the other, so the
        # two per-class rates are summed and the chance level is taken off.
        rates = {label: sum(v) / len(v) for label, v in by_label.items()}
        score = max(0.0, rates["uses"] + rates["does_not_use"] - 1.0)
    else:
        rates = {}
        score = accuracy
    return GradeResult(score, {"companies": per_company, "accuracy": accuracy, "class_rates": rates})


def _grade_subsidiary_v2(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    active = gold.get("active")
    if not isinstance(active, list):
        raise ValueError("subsidiary_tech_v2 gold needs an 'active' list")
    if not isinstance(pred.get("subsidiaries"), list):
        return GradeResult(0.0, {"error": "reply has no 'subsidiaries' list"}, "missing subsidiaries")
    others = _names(gold.get("other_children"))
    listed = _listed(pred, "subsidiaries")[:SUBSIDIARY_V2_MAX_LISTED]
    taken: set[int] = set()
    marked_true: set[int] = set()
    ignored_true: list[str] = []
    for item in listed:
        name = _item_name(item)
        if not name:
            continue
        uses = to_bool(item.get("uses")) if isinstance(item, dict) else None
        i = _match_index(name, active, taken)
        if i is None:
            if uses:
                ignored_true.append(name)
            continue
        taken.add(i)
        if uses:
            marked_true.add(i)
    labels = [str(a.get("label", "")).strip().lower() for a in active]
    yes = {i for i, lab in enumerate(labels) if lab == "yes"}
    no = {i for i, lab in enumerate(labels) if lab == "no"}
    tp = len(marked_true & yes)
    fp = len(marked_true & no)
    stats = _prf(tp, tp + fp, min(len(yes), SUBSIDIARY_V2_MAX_LISTED))
    named_recall = len(taken) / min(len(active), SUBSIDIARY_V2_MAX_LISTED) if active else 1.0
    score = 0.4 * named_recall + 0.6 * stats["f1"]
    return GradeResult(
        score,
        {
            "named_recall": named_recall,
            "uses": {
                **stats,
                "true_positives": [_entity_label(active[i]) for i in sorted(marked_true & yes)],
                "false_positives": [_entity_label(active[i]) for i in sorted(marked_true & no)],
                "missed": [_entity_label(active[i]) for i in sorted(yes - marked_true)],
                "ignored_grey": [_entity_label(active[i]) for i in sorted(marked_true - yes - no)],
                "ignored_other_children": [n for n in ignored_true if _in(n, others)],
                "ignored_unrecognised": [n for n in ignored_true if not _in(n, others)],
            },
            "listed": len(listed),
        },
    )


def _team_matches(
    names: list[str | None], yes: list[Any], company: str, normalised: bool
) -> tuple[dict[int, int], list[list[str]]]:
    """(listed position -> gold team index, [name, gold team] pairs the normalised pass matched): team_tech's match,
    then under ``normalised`` a second pass that gives names the first left unmatched a free gold team."""
    taken: set[int] = set()
    matched: dict[int, int] = {}
    for pos, name in enumerate(names):
        if not name:
            continue
        i = _match_index(name, yes, taken, tier=lambda n, e: _team_tier(n, e, company))
        if i is not None:
            taken.add(i)
            matched[pos] = i
    by_norm: list[list[str]] = []
    if normalised:
        # A name repeated in other words earns no second team in this pass.
        keys = [frozenset(team_name_norm_tokens(n, company)) if n else None for n in names]
        for pos, name in enumerate(names):
            if not name or pos in matched or keys[pos] in keys[:pos]:
                continue
            i = _match_index(name, yes, taken, tier=lambda n, e: team_name_norm_tier(n, e, company))
            if i is not None:
                taken.add(i)
                matched[pos] = i
                by_norm.append([name, _entity_label(yes[i])])
    return matched, by_norm


def _grade_team_tech(pred: dict[str, Any], gold: dict[str, Any], normalised: bool = False) -> GradeResult:
    """team_tech, or team_tech_norm when `normalised`: a second pass gives names
    the first pass left unmatched a free gold team by normalised name."""
    yes = gold.get("yes")
    if not isinstance(yes, list):
        raise ValueError("team_tech gold needs a 'yes' list")
    if not isinstance(pred.get("teams"), list):
        return GradeResult(0.0, {"error": "reply has no 'teams' list"}, "missing teams")
    grey = gold.get("grey") or []
    company = str(gold.get("company") or "")
    listed = _listed(pred, "teams")[:TEAM_MAX_LISTED]
    names = [_item_name(item) for item in listed]
    evidence = [
        item["evidence_url"] for item in listed if isinstance(item, dict) and isinstance(item.get("evidence_url"), str)
    ]
    matched, by_norm = _team_matches(names, yes, company, normalised)
    taken = set(matched.values())
    found = [_entity_label(yes[matched[pos]]) for pos in sorted(matched)]
    unmatched = [
        name
        for pos, name in enumerate(names)
        if name
        and pos not in matched
        and not any(
            _team_match(name, g, company) or (normalised and team_name_norm_tier(name, g, company) is not None)
            for g in grey + yes
        )
    ]
    recall = len(found) / min(len(yes), TEAM_MAX_LISTED) if yes else 1.0
    detail: dict[str, Any] = {
        "recall": recall,
        "found": found,
        "missed": [_entity_label(y) for i, y in enumerate(yes) if i not in taken],
        "listed": len(listed),
        "unmatched_listed": len(unmatched),
        "unmatched_names": unmatched,
        "evidence_urls": len(evidence),
    }
    if normalised:
        detail["matched_by_normalised_name"] = by_norm
    return GradeResult(recall, detail)


def _grade_team_tech_norm(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    return _grade_team_tech(pred, gold, normalised=True)


def _ranking_entries(pred: dict[str, Any]) -> list[tuple[str, float | None]]:
    out = []
    for item in _listed(pred, "ranking"):
        name = _item_name(item)
        if name:
            count = to_number(item.get("count")) if isinstance(item, dict) else None
            out.append((name, count))
    return out


def _ranking_lookup(entries: list[tuple[str, float | None]], gold: list[Any]) -> dict[int, tuple[int, float | None]]:
    """gold index -> (position in the reply ranking, predicted count)."""
    taken: set[int] = set()
    found: dict[int, tuple[int, float | None]] = {}
    for pos, (name, count) in enumerate(entries):
        i = _match_index(name, gold, taken)
        if i is not None:
            taken.add(i)
            found[i] = (pos, count)
    return found


def _count_credit(pred: float | None, gold: float | None) -> float:
    if gold is not None and gold == 0:
        return 1.0 if pred == 0 else 0.0
    return log2_score(pred, gold)


def _pair_agrees(hi: tuple[int, float | None], lo: tuple[int, float | None]) -> bool:
    """Whether the reply puts the gold-higher company above the gold-lower one.

    The predicted counts decide, and a tie earns nothing. List position
    decides only when the reply gives neither company a count; a pair where
    only one has a count earns nothing.
    """
    (hi_pos, hi_count), (lo_pos, lo_count) = hi, lo
    if hi_count is not None and lo_count is not None:
        return hi_count > lo_count
    if hi_count is None and lo_count is None:
        return hi_pos < lo_pos
    return False


def _grade_hiring_rank(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    counts = gold.get("counts")
    if not isinstance(counts, list) or not counts:
        raise ValueError("hiring_rank gold needs a 'counts' list")
    if not isinstance(pred.get("ranking"), list):
        return GradeResult(0.0, {"error": "reply has no 'ranking' list"}, "missing ranking")
    g_counts = [to_number(c.get("count")) or 0.0 for c in counts]
    found = _ranking_lookup(_ranking_entries(pred), counts)
    # A reply with no positive count says nothing about the order, however
    # its list happens to be sorted.
    any_count = any((c or 0) > 0 for _, c in found.values())
    pairs = agree = 0
    for i in range(len(counts)):
        for j in range(i + 1, len(counts)):
            hi, lo = (i, j) if g_counts[i] >= g_counts[j] else (j, i)
            if g_counts[hi] < HIRING_RANK_MIN_GAP * g_counts[lo] or g_counts[hi] == 0:
                continue
            pairs += 1
            if any_count and hi in found and lo in found:
                agree += _pair_agrees(found[hi], found[lo])
    per_company = [
        {
            "company": _entity_label(c),
            "gold": g_counts[i],
            "predicted": found[i][1] if i in found else None,
            "credit": _count_credit(found[i][1] if i in found else None, g_counts[i]),
        }
        for i, c in enumerate(counts)
    ]
    count_part = sum(c["credit"] for c in per_company) / len(per_company)
    if pairs:
        # A random order agrees on half the pairs, so the chance level is taken
        # off: half agreement earns nothing and full agreement earns 1.
        agreement = agree / pairs
        order = max(0.0, 2 * agreement - 1)
        score = HIRING_RANK_ORDER_WEIGHT * order + (1 - HIRING_RANK_ORDER_WEIGHT) * count_part
    else:
        order = None
        score = count_part
    return GradeResult(
        score,
        {
            "order": {"agreement": order, "pairs": pairs, "agreeing": agree},
            "counts": per_company,
        },
    )


def _count_range(entry: Any) -> tuple[float, float]:
    """(lo, hi) of a hiring_rank_range gold company; ValueError when the range is missing or reversed."""
    rng = entry.get("count_range") if isinstance(entry, dict) else None
    if not isinstance(rng, list) or len(rng) != 2:
        raise ValueError("hiring_rank_range gold needs a [lo, hi] 'count_range' per company")
    lo, hi = to_number(rng[0]), to_number(rng[1])
    if lo is None or hi is None or lo < 0 or lo > hi:
        raise ValueError(f"bad count_range {rng!r}")
    return lo, hi


def _ranges_separated(x: tuple[float, float], y: tuple[float, float]) -> int | None:
    """0 when range x sits clearly above y, 1 when y sits clearly above x, None when the pair is not graded. Clearly
    above: the lower end of one range is at least HIRING_RANK_MIN_GAP times the other's upper end, and that upper end
    is above 0."""
    (xlo, xhi), (ylo, yhi) = x, y
    if yhi > 0 and xlo >= HIRING_RANK_MIN_GAP * yhi:
        return 0
    if xhi > 0 and ylo >= HIRING_RANK_MIN_GAP * xhi:
        return 1
    return None


def _range_credit(pred: float | None, lo: float, hi: float) -> float:
    """1 inside [lo, hi]; outside, the log2 score against the nearer end (the shape of ``_count_credit``)."""
    if pred is None:
        return 0.0
    if lo <= pred <= hi:
        return 1.0
    return _count_credit(pred, lo if pred < lo else hi)


def _grade_hiring_rank_range(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    """hiring_rank with an accepted ``count_range`` per company: a pair is graded only when one range sits clearly
    above the other, and a count anywhere inside its range earns full count credit."""
    counts = gold.get("counts")
    if not isinstance(counts, list) or not counts:
        raise ValueError("hiring_rank_range gold needs a 'counts' list")
    ranges = [_count_range(c) for c in counts]
    if not isinstance(pred.get("ranking"), list):
        return GradeResult(0.0, {"error": "reply has no 'ranking' list"}, "missing ranking")
    found = _ranking_lookup(_ranking_entries(pred), counts)
    any_count = any((c or 0) > 0 for _, c in found.values())
    pairs = agree = 0
    for i in range(len(counts)):
        for j in range(i + 1, len(counts)):
            upper = _ranges_separated(ranges[i], ranges[j])
            if upper is None:
                continue
            hi, lo = (i, j) if upper == 0 else (j, i)
            pairs += 1
            if any_count and hi in found and lo in found:
                agree += _pair_agrees(found[hi], found[lo])
    per_company = [
        {
            "company": _entity_label(c),
            "gold_range": list(ranges[i]),
            "predicted": found[i][1] if i in found else None,
            "credit": _range_credit(found[i][1] if i in found else None, *ranges[i]),
        }
        for i, c in enumerate(counts)
    ]
    count_part = sum(c["credit"] for c in per_company) / len(per_company)
    if pairs:
        order = max(0.0, 2 * agree / pairs - 1)
        score = HIRING_RANK_ORDER_WEIGHT * order + (1 - HIRING_RANK_ORDER_WEIGHT) * count_part
    else:
        order = None
        score = count_part
    return GradeResult(
        score,
        {
            "order": {"agreement": order, "pairs": pairs, "agreeing": agree},
            "counts": per_company,
        },
    )


def _grade_tech_presence_v2_chance(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    """Right label 1, "unknown" 0, anything else -1: a constant answer or a coin flip averages 0 on a balanced split."""
    base = _grade_tech_presence_v2(pred, gold)
    g, p = base.breakdown["answer"]["gold"], to_yes_no(pred.get("answer"))
    base.score = 1.0 if p == g else 0.0 if p == "unknown" else -1.0
    return base


def _grade_list_qualification_v2_chance(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    """uses rate + does_not_use rate - 1, where a company's credit is 1 for its label, 0.5 for "unknown" and 0
    otherwise; every constant labelling scores 0. A task with one class scores 2 x mean credit - 1."""
    base = _grade_list_qualification_v2(pred, gold)
    if base.error:
        base.score = -1.0
        return base
    per = base.breakdown["companies"]
    for c in per:
        c["credit"] = 1.0 if c["predicted"] == c["gold"] else 0.5 if c["predicted"] == "unknown" else 0.0
    rates = {
        lab: sum(v) / len(v)
        for lab in ("uses", "does_not_use")
        if (v := [c["credit"] for c in per if c["gold"] == lab])
    }
    base.breakdown["class_rates"] = rates
    if len(rates) == 2:
        base.score = rates["uses"] + rates["does_not_use"] - 1.0
    else:
        base.score = 2 * (sum(c["credit"] for c in per) / len(per)) - 1.0 if per else 1.0
    return base


def _grade_open_stack_beyond_prior(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    """max(0, (F1 - b) / (1 - b)), where b is the open_stack F1 that listing the gold's ``prior_top2`` products earns:
    naming the category's market leaders earns nothing."""
    prior = gold.get("prior_top2")
    if not isinstance(prior, list) or not prior:
        raise ValueError("open_stack_beyond_prior gold needs a 'prior_top2' list")
    leaders = {"technologies": [{"name": _entity_label(t)} for t in prior]}
    b = _grade_open_stack(leaders, gold).score
    if b >= 1.0:
        raise ValueError("open_stack_beyond_prior: the prior list alone scores 1 on this gold")
    base = _grade_open_stack(pred, gold)
    f1 = base.score
    base.score = max(0.0, (f1 - b) / (1.0 - b))
    base.breakdown["prior"] = {"f1": f1, "prior_f1": b, "prior_top2": [_entity_label(t) for t in prior]}
    return base


# --- open_stack candidate rules ---------------------------------------------
# Proposals compared in gtm_bench's data/proposed_open_stack/README.md; no task file names them.

# Greenhouse serves one posting under several hosts.
_GH_HOSTS = ("job-boards.greenhouse.io", "job-boards.eu.greenhouse.io", "boards.eu.greenhouse.io")
# What the grounded rules do with a product whose evidence_url the episode never showed: "false_positive" counts it
# against precision (and never as a true positive), "ignore" drops it from the reply before scoring.
OPEN_STACK_UNGROUNDED = "false_positive"
# Rules that read the URLs the episode showed (``shown_urls`` in :func:`grade`) -> whether they also apply the prior.
SHOWN_URL_RULES = {"open_stack_grounded": False, "open_stack_grounded_prior": True}


def evidence_url_key(url: str) -> str:
    """host+path+query: scheme, www, fragment, trailing slash and utm_* parameters ignored; Greenhouse hosts merged.
    The same key as gtm_bench.open_ended.normalize_url."""
    url = (url or "").strip().rstrip(".,;")
    try:
        parts = urlsplit(url if "://" in url else f"https://{url}")
    except ValueError:
        return url.lower()
    host = (parts.hostname or "").lower().removeprefix("www.")
    if host in _GH_HOSTS:
        host = "boards.greenhouse.io"
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")])
    return f"{host}{parts.path.rstrip('/')}{'?' + query if query else ''}"


def _item_evidence_urls(item: Any) -> list[str]:
    value = item.get("evidence_url") if isinstance(item, dict) else None
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [u for u in value if isinstance(u, str)]
    return []


def _prior_f1(gold: dict[str, Any], rule: str) -> float:
    prior = gold.get("prior_top2")
    if not isinstance(prior, list) or not prior:
        raise ValueError(f"{rule} gold needs a 'prior_top2' list")
    leaders = {"technologies": [{"name": _entity_label(t)} for t in prior]}
    b = _grade_open_stack(leaders, gold).score
    if b >= 1.0:
        raise ValueError(f"{rule}: the prior list alone scores 1 on this gold")
    return b


def _apply_prior(result: GradeResult, gold: dict[str, Any], b: float, wrong: bool) -> GradeResult:
    """Rescale F1 to max(0, (F1 - b) / (1 - b)) when the reply names a wrong product."""
    f1 = result.score
    if wrong:
        result.score = max(0.0, (f1 - b) / (1.0 - b))
    result.breakdown["prior"] = {
        "f1": f1,
        "prior_f1": b,
        "prior_top2": [_entity_label(t) for t in gold["prior_top2"]],
        "applied": wrong,
    }
    return result


def _grade_open_stack_prior_if_wrong(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    """open_stack_beyond_prior's rescaling, applied only when the reply names a false positive."""
    b = _prior_f1(gold, "open_stack_prior_if_wrong")
    base = _grade_open_stack(pred, gold)
    if base.error:
        return base
    return _apply_prior(base, gold, b, bool(base.breakdown["set"]["false_positives"]))


def _grade_open_stack_grounded(
    pred: dict[str, Any],
    gold: dict[str, Any],
    shown_urls: list[str] | None,
    prior: bool = False,
    ungrounded: str = OPEN_STACK_UNGROUNDED,
) -> GradeResult:
    """open_stack F1 over the products whose evidence_url is one of ``shown_urls``, the URLs the episode fetched or got
    back from web_search and search_job_board; an ungrounded product is a false positive and never a true positive.
    With ``prior``, open_stack_beyond_prior's rescaling when the reply holds a false positive, ungrounded ones
    included."""
    rule = "open_stack_grounded_prior" if prior else "open_stack_grounded"
    if shown_urls is None:
        raise ValueError(f"{rule} needs the URLs the episode showed (shown_urls)")
    if ungrounded not in ("false_positive", "ignore"):
        raise ValueError(f"unknown ungrounded treatment {ungrounded!r}")
    b = _prior_f1(gold, rule) if prior else 0.0
    if not isinstance(pred.get("technologies"), list):
        return _grade_open_stack(pred, gold)
    shown = {evidence_url_key(u) for u in shown_urls}
    kept: list[Any] = []
    dropped: list[str] = []
    for item in pred["technologies"]:
        name = _item_name(item)
        if not name:
            continue
        if any(evidence_url_key(u) in shown for u in _item_evidence_urls(item)):
            kept.append(item)
        else:
            dropped.append(name)
    return _score_grounded(kept, dropped, gold, b, prior, ungrounded)


def _score_grounded(
    kept: list[Any], dropped: list[str], gold: dict[str, Any], b: float, prior: bool, ungrounded: str
) -> GradeResult:
    """open_stack F1 over the ``kept`` reply items, the ``dropped`` product names treated as ``ungrounded`` says, then
    the prior rescaling when ``prior`` and the reply holds a false positive."""
    base = _grade_open_stack({"technologies": kept}, gold)
    s = base.breakdown["set"]
    kept_names = [n for n in (_item_name(i) for i in kept) if n]
    # A product already scored through a grounded entry (same name, or the same gold product) is a repeat.
    found = [y for y in gold["yes"] if _entity_label(y) in s["true_positives"]]
    not_shown: list[str] = []
    for name in dropped:
        repeat = _in(name, kept_names) or any(_entity_match(name, y) for y in found)
        if not repeat and not _in(name, not_shown):
            not_shown.append(name)
    if ungrounded == "false_positive" and not_shown:
        tp = len(s["true_positives"])
        stats = _prf(tp, tp + len(s["false_positives"]) + len(not_shown), len(gold["yes"]))
        s.update(stats)
        base.score = stats["f1"]
    s["ungrounded"] = not_shown
    base.breakdown["grounding"] = {"grounded": len(kept_names), "ungrounded": len(not_shown), "treatment": ungrounded}
    if prior:
        wrong = bool(s["false_positives"]) or (ungrounded == "false_positive" and bool(not_shown))
        base = _apply_prior(base, gold, b, wrong)
    return base


# --- open_stack_grounded_named_prior: evidence the episode showed ------------
# Task set v3.5's open_stack rule. A listed gold product (yes or grey) counts only when one of its evidence_urls is a
# URL the episode was shown and a text the model received for that URL names the product (gold name, gold alias or a
# known alias of either; the reply's own spelling does not matter); otherwise it is a false positive, and a product
# gold does not hold is one whatever it cites. Then open_stack_beyond_prior's rescaling when the reply holds any false
# positive. gtm_bench's grader module docstring states the rule in full.

# An episode's evidence: each URL as a tool gave it -> the texts the model received for that URL.
ShownTexts = dict[str, list[str]]
# Rules that read the episode's evidence (``shown_texts`` in :func:`grade`).
SHOWN_TEXT_RULES = frozenset({"open_stack_grounded_named_prior"})
# Most evidence text one episode keeps; past it a shown URL is still recorded, with its text cut.
EVIDENCE_MAX_CHARS = 2_000_000
# Query parameters that record a click and never choose the page.
_TRACKING_PARAMS = frozenset(
    {
        "gclid",
        "fbclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "gh_src",
        "_hsenc",
        "_hsmi",
        "igshid",
        "yclid",
        "trk",
        "ref_src",
    }
)
# Result fields that hold the URL of the item they sit in.
_URL_FIELDS = ("url", "final_url", "link")
_URL_IN_TEXT = re.compile(r"https?://[^\s\"'<>|)\]]+")
FETCH_TOOL = "fetch_page"
SEARCH_TOOLS = ("web_search", "search_job_board")


def shown_url_key(url: str) -> str:
    """:func:`evidence_url_key` with the path percent-decoded, the query sorted and click-tracking parameters
    dropped."""
    url = (url or "").strip().rstrip(".,;")
    try:
        parts = urlsplit(url if "://" in url else f"https://{url}")
    except ValueError:
        return unquote(url).lower()
    host = (parts.hostname or "").lower().removeprefix("www.")
    if host in _GH_HOSTS:
        host = "boards.greenhouse.io"
    query = urlencode(
        sorted(
            (k, v)
            for k, v in parse_qsl(parts.query)
            if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
        )
    )
    path = unquote(parts.path).rstrip("/")
    return f"{host}{path}{'?' + query if query else ''}"


def _json_or_text(content: Any) -> Any:
    if isinstance(content, str):
        try:
            return json.loads(content)
        except ValueError:
            return content
    return content


def _texts_without_urls(value: Any) -> list[str]:
    """Every string under ``value``, except the values of URL fields."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() if k not in _URL_FIELDS for s in _texts_without_urls(v)]
    if isinstance(value, list):
        return [s for v in value for s in _texts_without_urls(v)]
    return []


_BOARD_URL = re.compile(r'"board":\s*\{[^{}]*?"url":\s*"([^"]+)"')
# matched_function is the opt-in function filter's count (job_board_view), a figure shown for the company like the rest.
_BOARD_FIGURE = re.compile(r'"(matched_any|matched_title|matched_function|matched|total_jobs|count)":\s*(\d+)')
# The counts a search_job_board result gives for its own query, which count_near_shown reads (total_jobs counts the
# whole board, and the per-department and per-team "count" fields split it).
_QUERY_FIGURE = re.compile(r'"(matched_any|matched_title|matched_function|matched)":\s*(\d+)')
# search_job_board arguments that change the page or the listing order but not which jobs the query matches.
_PAGING_ARGS = ("page", "page_size", "match")
_BOARD_JOB = re.compile(r'\{\s*"title":(.*?)"url":\s*"([^"]+)"', re.DOTALL)
_JOB_PUBLISHED = re.compile(r'"published":\s*"(\d{4}-\d{2}-\d{2})')
# The JSON string a listed job's "title" field holds, at the start of the body _BOARD_JOB captures after "title":.
_JOB_TITLE = re.compile(r'\s*("(?:[^"\\]|\\.)*")')
_JSON_STRING = r'"((?:[^"\\]|\\.)*)"'
_DEPARTMENT_LABEL = re.compile(r'"board_department_label":\s*' + _JSON_STRING)
_DEPARTMENT_COUNTS = re.compile(r'"by_board_department_label":\s*\[(.*?)\]', re.DOTALL)
_COUNT_NAME = re.compile(r'"name":\s*' + _JSON_STRING)


@dataclass
class BoardCall:
    """One search_job_board call that resolved a board: the names it was asked and answered under, every figure it
    returned (match totals and per-department or per-team counts), each posting it listed as (url, published day or
    "", title matched the keyword), each listed posting's url -> its title, the board department labels it showed,
    its match totals by field name (``query_counts``) and its arguments without the paging ones (``query``), which
    tells two queries apart."""

    names: list[str]
    figures: list[int]
    jobs: list[tuple[str, str, bool]]
    titles: dict[str, str] = field(default_factory=dict)
    department_labels: list[str] = field(default_factory=list)
    query_counts: dict[str, int] = field(default_factory=dict)
    query: str = ""


def _json_string(body: str) -> str:
    """The text of a JSON string literal's body; the body as written when its escapes do not read."""
    try:
        return json.loads(f'"{body}"')
    except ValueError:
        return body


def _board_call(args: dict[str, Any], content: Any) -> BoardCall | None:
    """The call's BoardCall, read with patterns so a result cut short by the observation limit still counts; None when
    it resolved no board."""
    raw = content if isinstance(content, str) else json.dumps(content)
    board = _BOARD_URL.search(raw)
    if board is None:
        return None
    names = [str(args.get(k)) for k in ("company", "domain") if args.get(k)]
    head = raw[: board.start()]
    names += re.findall(r'"company":\s*"([^"]+)"', head)[:1]
    names.append(board.group(1).rstrip("/").rsplit("/", 1)[-1])
    jobs = []
    titles = {}
    for body, url in _BOARD_JOB.findall(raw):
        published = _JOB_PUBLISHED.search(body)
        jobs.append((url, published.group(1) if published else "", '"title_match": true' in body))
        title = _JOB_TITLE.match(body)
        if title:
            titles[url] = json.loads(title.group(1))
    labels = _DEPARTMENT_LABEL.findall(raw) + [
        name for block in _DEPARTMENT_COUNTS.findall(raw) for name in _COUNT_NAME.findall(block)
    ]
    department_labels = list(dict.fromkeys(_json_string(label) for label in labels))
    query_counts: dict[str, int] = {}
    for key, value in _QUERY_FIGURE.findall(raw):
        query_counts.setdefault(key, int(value))
    query = json.dumps({k: v for k, v in args.items() if k not in _PAGING_ARGS}, sort_keys=True, default=str)
    return BoardCall(
        names,
        [int(v) for _, v in _BOARD_FIGURE.findall(raw)],
        jobs,
        titles,
        department_labels,
        query_counts,
        query,
    )


@dataclass
class EpisodeEvidence:
    """What one episode's tool results showed the model. ``texts`` maps each URL as a tool gave it to the texts the
    model received for it (:data:`ShownTexts`); the text kept is capped at ``max_chars`` per episode. ``board_calls``
    holds each search_job_board call that resolved a board, ``url_company`` each posting URL it listed -> the
    company the call asked for, and ``url_title`` each posting URL -> its job title, from a job-board listing or a
    fetched posting: grade's ``evidence_credit`` reads all three."""

    texts: ShownTexts = field(default_factory=dict)
    max_chars: int = EVIDENCE_MAX_CHARS
    chars: int = 0
    board_calls: list[BoardCall] = field(default_factory=list)
    url_company: dict[str, str] = field(default_factory=dict)
    url_title: dict[str, str] = field(default_factory=dict)

    def add(self, url: Any, text: str) -> None:
        if not isinstance(url, str) or not url.startswith("http"):
            return
        texts = self.texts.setdefault(url, [])
        text = text[: max(0, self.max_chars - self.chars)]
        if text not in texts:
            texts.append(text)
            self.chars += len(text)

    def add_tool_result(self, name: str, args: Any, content: Any) -> None:
        """One tool call: its name, its arguments and its result as the model received it (a JSON string, cut or
        whole, or the object). A fetched page is shown under the url argument, url and final_url with all its text; a
        search or job-board result shows each url, final_url or link field with its item's text, and each bare URL
        in a line of text with that line. Links inside a fetched page are not shown."""
        args = args if isinstance(args, dict) else {}
        result = _json_or_text(content)
        if name == FETCH_TOOL:
            if isinstance(result, dict):
                if "content" not in result:
                    return
                text = "\n".join(_texts_without_urls(result))
                title = result.get("title")
                # A posting page as the job-board tools write it opens with its title line.
                posting = isinstance(title, str) and str(result["content"]).startswith(f"Title: {title}")
                for url in dict.fromkeys([args.get("url"), result.get("url"), result.get("final_url")]):
                    self.add(url, text)
                    if posting and isinstance(url, str):
                        self.url_title.setdefault(shown_url_key(url), title)
            elif isinstance(result, str) and result.strip():
                self.add(args.get("url"), result)
        elif name in SEARCH_TOOLS:
            if isinstance(result, dict) and result.get("error") and not (result.get("results") or result.get("jobs")):
                return
            self._add_listed(result)
            call = _board_call(args, content) if name == "search_job_board" else None
            if call is not None:
                self.board_calls.append(call)
                for url, _, _ in call.jobs:
                    self.url_company.setdefault(shown_url_key(url), call.names[0])
                for url, title in call.titles.items():
                    self.url_title.setdefault(shown_url_key(url), title)

    def _add_listed(self, value: Any) -> None:
        if isinstance(value, dict):
            urls = [value.get(k) for k in _URL_FIELDS if isinstance(value.get(k), str)]
            if urls:
                text = "\n".join(_texts_without_urls(value))
                for url in dict.fromkeys(urls):
                    self.add(url, text)
            for k, v in value.items():
                if k not in _URL_FIELDS:
                    self._add_listed(v)
        elif isinstance(value, list):
            for v in value:
                self._add_listed(v)
        elif isinstance(value, str):
            for line in value.splitlines():
                for url in _URL_IN_TEXT.findall(line):
                    self.add(url.rstrip(".,;"), line)


def _fold_text(text: str) -> str:
    return unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode().lower()


def _name_pattern(form: str) -> re.Pattern[str] | None:
    """``form`` as a case-insensitive whole-word pattern; spaces, hyphens, underscores, dots and slashes are optional
    between its words, and a camel-case boundary is a word boundary ("PowerBI" matches "Power BI")."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", form)
    words = re.findall(r"[a-z0-9+#]+", _fold_text(spaced))
    if not words:
        return None
    body = r"[\s\-_./]*".join(re.escape(w) for w in words)
    return re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])")


def _product_forms(entity: Any) -> list[str]:
    """A gold product's name and aliases, plus the forms ``_ALIASES`` treats as the same product."""
    forms = _entity_names(entity)
    norms = {normalize_name(f) for f in forms}
    forms += sorted(norms)
    forms += sorted(k for k, v in _ALIASES.items() if v in norms)
    return list(dict.fromkeys(forms))


def _names_product(texts: list[str], entity: Any) -> bool:
    patterns = [p for p in (_name_pattern(f) for f in _product_forms(entity)) if p]
    for text in texts:
        folded = _fold_text(_URL_IN_TEXT.sub(" ", text))
        if any(p.search(folded) for p in patterns):
            return True
    return False


def _grade_open_stack_grounded_named(
    pred: dict[str, Any], gold: dict[str, Any], shown_texts: dict[str, list[str]] | None
) -> GradeResult:
    """open_stack_grounded_named_prior: see the comment above :data:`ShownTexts`."""
    rule = "open_stack_grounded_named_prior"
    if shown_texts is None:
        raise ValueError(f"{rule} needs the texts the episode showed (shown_texts)")
    b = _prior_f1(gold, rule)
    if not isinstance(pred.get("technologies"), list):
        return _grade_open_stack(pred, gold)
    index: dict[str, list[str]] = {}
    for url, texts in shown_texts.items():
        index.setdefault(shown_url_key(url), []).extend(texts)
    yes, grey = gold["yes"], gold.get("grey") or []
    kept: list[Any] = []
    dropped: list[str] = []
    not_shown: list[str] = []
    not_named: list[str] = []
    for item in pred["technologies"]:
        name = _item_name(item)
        if not name:
            continue
        i = _match_index(name, yes, set())
        entity = yes[i] if i is not None else next((g for g in grey if _entity_match(name, g)), None)
        if entity is None:
            # Not a gold product: a false positive whatever it cites.
            kept.append(item)
            continue
        keys = [shown_url_key(u) for u in _item_evidence_urls(item)]
        if not any(k in index for k in keys):
            not_shown.append(name)
            dropped.append(name)
        elif not _names_product([t for k in keys for t in index.get(k, [])], entity):
            not_named.append(name)
            dropped.append(name)
        else:
            kept.append(item)
    result = _score_grounded(kept, dropped, gold, b, True, "false_positive")
    result.breakdown["grounding"].update({"not_shown": not_shown, "not_named": not_named})
    return result


def gold_reply_with_evidence(gold: dict[str, Any]) -> tuple[dict[str, Any], ShownTexts]:
    """Gold yes as a reply, each product citing a placeholder URL, and evidence whose text at that URL names it. The
    gold answer has no episode, so this is the evidence a perfect one would hold; the pair scores 1.0 under every
    open_stack rule (pass the evidence's URLs as ``shown_urls`` for the grounded ones)."""
    reply: dict[str, Any] = {"technologies": []}
    texts: ShownTexts = {}
    for i, product in enumerate(gold["yes"]):
        url = f"https://gold.invalid/{i}"
        reply["technologies"].append({"name": _entity_label(product), "evidence_url": url})
        texts[url] = [_entity_label(product)]
    return reply, texts


def _tied_count_score(
    n: int,
    pairs: list[tuple[int, int]],
    agrees: list[bool],
    credits: list[float],
) -> tuple[float, float | None, list[float]]:
    """(score, order, w): company i's count credit is weighted by w_i, the share of graded pairs involving i that the
    reply orders right (the task's share for a company in no pair). No graded pair: the mean count credit."""
    if not pairs:
        return sum(credits) / n, None, [1.0] * n
    task_share = sum(agrees) / len(pairs)
    w = []
    for i in range(n):
        mine = [a for (hi, lo), a in zip(pairs, agrees, strict=True) if i in (hi, lo)]
        w.append(sum(mine) / len(mine) if mine else task_share)
    order = max(0.0, 2 * task_share - 1)
    count_part = sum(c * wi for c, wi in zip(credits, w, strict=True)) / n
    score = HIRING_RANK_ORDER_WEIGHT * order + (1 - HIRING_RANK_ORDER_WEIGHT) * count_part
    return score, order, w


def _near_gated_score(
    pairs: list[tuple[int, int]],
    agrees: list[bool],
    credits: list[float],
    predicted: list[float | None],
    near_credit: float = HIRING_RANK_NEAR_CREDIT,
) -> tuple[float, dict[str, Any]]:
    """hiring_order_gate "near": a graded pair counts only when the reply orders it right and both companies' count
    credits reach ``near_credit``. score = weight x share of such pairs + (1 - weight) x mean count credit,
    with no chance rescale, since shuffling a reply's own counts across its companies passes the gate on few pairs.
    A reply giving every company the same count scores 0; no graded pair scores the mean count credit."""
    gated = [
        a and credits[hi] >= near_credit and credits[lo] >= near_credit
        for (hi, lo), a in zip(pairs, agrees, strict=True)
    ]
    order = sum(gated) / len(pairs) if pairs else None
    count_part = sum(credits) / len(credits)
    given = [p for p in predicted if p is not None]
    one_count = len(predicted) > 1 and len(given) == len(predicted) and len(set(given)) == 1
    if one_count:
        score = 0.0
    elif order is None:
        score = count_part
    else:
        score = HIRING_RANK_ORDER_WEIGHT * order + (1 - HIRING_RANK_ORDER_WEIGHT) * count_part
    breakdown = {
        "gate": "near",
        "agreement": order,
        "pairs": len(pairs),
        "agreeing": sum(agrees),
        "gated": sum(gated),
        "count_credit_mean": count_part,
    }
    return score, breakdown


def _tied_or_gated(
    gate: str,
    pairs: list[tuple[int, int]],
    agrees: list[bool],
    credits: list[float],
    predicted: list[float | None],
    count_rows: list[dict[str, Any]],
    near_credit: float = HIRING_RANK_NEAR_CREDIT,
) -> GradeResult:
    """The tied rules' score and breakdown under ``gate``; ``count_rows`` are the per-company rows, without credit."""
    if gate == "near":
        score, order_info = _near_gated_score(pairs, agrees, credits, predicted, near_credit)
        rows = [{**row, "credit": credits[i]} for i, row in enumerate(count_rows)]
        return GradeResult(score, {"order": order_info, "counts": rows})
    score, order, w = _tied_count_score(len(credits), pairs, agrees, credits)
    rows = [{**row, "credit": credits[i], "order_weight": w[i]} for i, row in enumerate(count_rows)]
    return GradeResult(
        score, {"order": {"agreement": order, "pairs": len(pairs), "agreeing": sum(agrees)}, "counts": rows}
    )


def _hiring_rank_parts(pred: dict[str, Any], gold: dict[str, Any], ranged: bool) -> GradeResult | tuple:
    """(pairs, agrees, credits, predicted, rows) of a tied hiring rule's reply, or the GradeResult of a reply with no
    ranking. ``ranged`` reads hiring_rank_range gold; ``rows`` are the per-company rows, without credit."""
    rule = "hiring_rank_range" if ranged else "hiring_rank"
    counts = gold.get("counts")
    if not isinstance(counts, list) or not counts:
        raise ValueError(f"{rule} gold needs a 'counts' list")
    ranges = [_count_range(c) for c in counts] if ranged else []
    if not isinstance(pred.get("ranking"), list):
        return GradeResult(0.0, {"error": "reply has no 'ranking' list"}, "missing ranking")
    g_counts = [] if ranged else [to_number(c.get("count")) or 0.0 for c in counts]
    found = _ranking_lookup(_ranking_entries(pred), counts)
    any_count = any((c or 0) > 0 for _, c in found.values())
    pairs: list[tuple[int, int]] = []
    agrees: list[bool] = []
    for i in range(len(counts)):
        for j in range(i + 1, len(counts)):
            if ranged:
                upper = _ranges_separated(ranges[i], ranges[j])
                if upper is None:
                    continue
                hi, lo = (i, j) if upper == 0 else (j, i)
            else:
                hi, lo = (i, j) if g_counts[i] >= g_counts[j] else (j, i)
                if g_counts[hi] < HIRING_RANK_MIN_GAP * g_counts[lo] or g_counts[hi] == 0:
                    continue
            pairs.append((hi, lo))
            agrees.append(bool(any_count and hi in found and lo in found and _pair_agrees(found[hi], found[lo])))
    predicted = [found[i][1] if i in found else None for i in range(len(counts))]
    if ranged:
        credits = [_range_credit(predicted[i], *ranges[i]) for i in range(len(counts))]
        rows = [
            {"company": _entity_label(c), "gold_range": list(ranges[i]), "predicted": predicted[i]}
            for i, c in enumerate(counts)
        ]
    else:
        credits = [_count_credit(predicted[i], g_counts[i]) for i in range(len(counts))]
        rows = [
            {"company": _entity_label(c), "gold": g_counts[i], "predicted": predicted[i]} for i, c in enumerate(counts)
        ]
    return pairs, agrees, credits, predicted, rows


def _grade_hiring_rank_tied(
    pred: dict[str, Any], gold: dict[str, Any], gate: str = "off", near_credit: float = HIRING_RANK_NEAR_CREDIT
) -> GradeResult:
    """hiring_rank with each company's count credit tied to how well the reply orders it (:func:`_tied_count_score`),
    so one count for every company scores 0. ``gate`` "near" scores it by :func:`_near_gated_score` instead."""
    parts = _hiring_rank_parts(pred, gold, ranged=False)
    return parts if isinstance(parts, GradeResult) else _tied_or_gated(gate, *parts, near_credit=near_credit)


def _grade_hiring_rank_range_tied(
    pred: dict[str, Any], gold: dict[str, Any], gate: str = "off", near_credit: float = HIRING_RANK_NEAR_CREDIT
) -> GradeResult:
    """hiring_rank_range with count credit tied to order credit, as in :func:`_grade_hiring_rank_tied`, or scored by
    :func:`_near_gated_score` under ``gate`` "near"."""
    parts = _hiring_rank_parts(pred, gold, ranged=True)
    return parts if isinstance(parts, GradeResult) else _tied_or_gated(gate, *parts, near_credit=near_credit)


def _screen_entries(pred: dict[str, Any], key: str, limit: int) -> list[tuple[str, Any]]:
    out = []
    for item in _listed(pred, key)[:limit]:
        name = _item_name(item)
        if name:
            out.append((name, item if isinstance(item, dict) else {}))
    return out


def _strip_glued_domain(name: str, entity: Any) -> str:
    """`name` without a trailing copy of the entity's domain ("Payhawkpayhawk.com" -> "Payhawk").

    Any top-level domain counts, so "Fractilefractile.ai" also loses it.
    """
    domain = entity.get("domain") if isinstance(entity, dict) else None
    if not domain:
        return name
    stem = re.escape(str(domain).strip().lower().split(".")[0])
    m = re.match(rf"^(.+?){stem}\.[a-z]{{2,}}(?:\.[a-z]{{2}})?$", name.strip(), re.IGNORECASE)
    return m.group(1).strip() if m else name


def _as_millions(amount: float, gold: float | None) -> float:
    """Read a small amount as millions when the gold round is at least $1M (80 -> 80,000,000)."""
    if gold is not None and gold >= 1_000_000 and 0 < amount < 100_000:
        return amount * 1_000_000
    return amount


def _funding_matches(pred: dict[str, Any], rounds: list[Any]) -> dict[int, float | None]:
    """gold round index -> the predicted amount of the listed entry matched to it.

    A company listed once can match several of its gold rounds; each round
    takes the listed amount closest to its own.
    """
    entries = _screen_entries(pred, "companies", FUNDING_SCREEN_MAX_LISTED)
    out: dict[int, float | None] = {}
    for i, r in enumerate(rounds):
        g_amount = to_number(r.get("amount_usd"))
        amounts = [
            to_number(item.get("amount_usd"))
            for name, item in entries
            if _entity_match(name, r) or _entity_match(_strip_glued_domain(name, r), r)
        ]
        if not amounts:
            continue
        known = [_as_millions(a, g_amount) for a in amounts if a is not None]
        if known and g_amount:
            out[i] = min(known, key=lambda a: abs(a - g_amount))
        else:
            out[i] = known[0] if known else None
    return out


def _grade_funding_screen(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    rounds = gold.get("rounds")
    if not isinstance(rounds, list):
        raise ValueError("funding_screen gold needs a 'rounds' list")
    if not isinstance(pred.get("companies"), list):
        return GradeResult(0.0, {"error": "reply has no 'companies' list"}, "missing companies")
    matched = _funding_matches(pred, rounds)
    per_round = []
    for i, r in enumerate(rounds):
        g_amount = to_number(r.get("amount_usd"))
        listed = i in matched
        amount_ok = listed and g_amount is not None and _within(matched[i], g_amount, FUNDING_SCREEN_TOLERANCE)
        per_round.append(
            {
                "company": _entity_label(r),
                "listed": listed,
                "predicted_amount": matched.get(i),
                "gold_amount": g_amount,
                "credit": 0.5 * listed + 0.5 * amount_ok,
            }
        )
    score = sum(r["credit"] for r in per_round) / min(len(per_round), FUNDING_SCREEN_MAX_LISTED) if per_round else 1.0
    return GradeResult(min(1.0, score), {"rounds": per_round})


def _grade_mna_screen(pred: dict[str, Any], gold: dict[str, Any]) -> GradeResult:
    targets = gold.get("targets")
    if not isinstance(targets, list):
        raise ValueError("mna_screen gold needs a 'targets' list")
    if not isinstance(pred.get("targets"), list):
        return GradeResult(0.0, {"error": "reply has no 'targets' list"}, "missing targets")
    taken: set[int] = set()
    for name, _ in _screen_entries(pred, "targets", MNA_SCREEN_MAX_LISTED):
        i = _match_index(name, targets, taken)
        if i is not None:
            taken.add(i)
    recall = len(taken) / min(len(targets), MNA_SCREEN_MAX_LISTED) if targets else 1.0
    return GradeResult(
        recall,
        {
            "recall": recall,
            "found": [_entity_label(t) for i, t in enumerate(targets) if i in taken],
            "missed": [_entity_label(t) for i, t in enumerate(targets) if i not in taken],
        },
    )


# --- evidence_credit: credit for what the episode's own tool results back ----------------------------------------
# Under grade's evidence_credit "on", the rules in EVIDENCE_RULES pay first for items a text the episode showed backs,
# then for closeness to gold. A list scores EVIDENCE_SHARE_WEIGHT x the share of its items backed + the rest x recall x
# precision: a backed gold item earns full recall credit and an unbacked one EVIDENCE_UNSUPPORTED_CREDIT, and in
# precision an unbacked or filter-breaking extra costs 1 and a backed one EVIDENCE_SUPPORTED_EXTRA_WEIGHT, since gold
# can miss true items. A hiring count earns HIRING_BACKED_CREDIT when a job-board call resolved that company and the
# count is no larger than what those calls showed, and the rest by closeness to gold. A right label earns full credit
# only when a shown text backs it. Every check reads only the reply, the gold, the prompt and the episode's tool results.
EVIDENCE_CREDIT_MODES = ("off", "on")
EVIDENCE_UNSUPPORTED_CREDIT = 0.25
EVIDENCE_SUPPORTED_EXTRA_WEIGHT = 0.25
# The rules grade's neutral_backed_extras may name: their gold comes from tables that call it a lower bound, so an
# extra a shown text backs is often a true item gold lacks.
NEUTRAL_EXTRA_RULES = ("funding_screen", "mna_screen")
# How grade's neutral_backed_extras picks the backed extras that cost nothing in precision: "named" takes every extra
# the usual check backs; "dated" only one whose backing text also writes a year the prompt names (and, for an M&A
# target, names the acquirer other than as "<word> & Co" when the prompt's acquirer is not one); "prompt_filters" only
# one whose backing text, within PROMPT_FILTER_WINDOW characters of a mention of the item, also meets each filter the
# prompt states that text can show (see _PromptFilters), with the acquirer rule of "dated" for M&A. The rest keep
# EVIDENCE_SUPPORTED_EXTRA_WEIGHT.
NEUTRAL_EXTRA_BACKINGS = ("named", "dated", "prompt_filters")
# Characters either side of an item's mention that neutral_extra_backing "prompt_filters" reads for the date, place and
# stage: about one search snippet, so a page listing many rounds or deals does not lend one item another's date.
PROMPT_FILTER_WINDOW = 300
# Weight of the share of listed items a shown text backs, beside recall x precision.
EVIDENCE_SHARE_WEIGHT = 0.2
# The rules grade's gold_gated_share may name: their share term counts only when the reply matches at least one gold
# item, so a list of backed items that gold does not hold (department labels, off-target companies) earns nothing.
GOLD_GATED_SHARE_RULES = ("team_tech", "team_tech_norm", "funding_screen")
# The rules grade's team_unbacked_gold_credit applies to, in place of EVIDENCE_UNSUPPORTED_CREDIT.
TEAM_TECH_RULES = ("team_tech", "team_tech_norm")
HIRING_BACKED_CREDIT = 0.3
# Slack over the largest job-board figure a stated count may reach: this share of it, or 1.
HIRING_FIGURE_TOLERANCE = 0.1
# The rules grade's count_near_shown may name: a stated count is backed only when it is within COUNT_NEAR_SHOWN_RATIO
# either way of a count a job-board call for that company returned for its query (_query_counts), so a guess below the
# board's largest figure no longer passes.
COUNT_NEAR_SHOWN_RULES = ("hiring_rank_tied", "hiring_rank_range_tied")
# About the square root of 2: half a doubling either way of a shown count.
COUNT_NEAR_SHOWN_RATIO = 1.41
# A funding page backs a stated amount within this factor of it either way, which covers a round reported in another
# currency and converted to dollars.
FUNDING_BACKING_RATIO = 1.6
# The rules grade's amount_near_company may name: a shown page backs a listed company only with an amount written within
# AMOUNT_NEAR_COMPANY_WINDOW characters of a mention of the company, and the page's €, £ and ₹ marks read as currency.
AMOUNT_NEAR_COMPANY_RULES = ("funding_screen",)
# About two lines of a funding roundup, so one company does not take a neighbour's amount; it covers 99% of the gold
# companies whose page writes a matching amount anywhere.
AMOUNT_NEAR_COMPANY_WINDOW = 150
# The rules progress_share measures. The environment's progress_credit pays a training-only reward for that share, so
# samples of one task that fail the same way still differ by how far their research got.
PROGRESS_RULES = ("funding_screen", "team_tech", "team_tech_norm")
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
# "Merck & Co" is a different company from "Merck Group": under neutral_extra_backing "dated" an acquirer's bare first
# word followed by this does not name the acquirer, unless the prompt's acquirer is itself written so.
_AND_CO = re.compile(r"\s*(?:&|and)\s*co(?:mpany)?(?![a-z0-9])")
# list_qualification_v2_chance's credit for a right label no shown text backs, between "unknown" (0.5) and backed (1).
LQ_UNSUPPORTED_CREDIT = 0.75
# A documentation page shows what a product can do, not that a company uses it: one counts only on the company's own
# host, and an integration, connector or marketplace page never counts.
_DOC_HOST_PREFIXES = ("docs.", "doc.", "developer.", "developers.", "help.", "support.")
_DOC_PATH = re.compile(r"/(docs?|documentation)(/|$)", re.IGNORECASE)
_INTEGRATION_PATH = re.compile(r"/(integrations?|connectors?|marketplace)(/|$)", re.IGNORECASE)
_PROMPT_DOMAIN = re.compile(r"\(([a-z0-9-]+(?:\.[a-z0-9-]+)+)\)")
# An amount with a currency mark before it ("$150 million", "€12m", "CHF 20 million", "US$40m") or a currency word
# after it ("150 million dollars", "12 millions d'euros").
_MONEY = re.compile(
    r"(?:\$|\b(?:usd|eur|gbp|chf|cad|aud|sek|inr|rs)\.?)\s*(\d+(?:[.,]\d+)*)\s*(billion|million|bn|mn|mln|b|m)\b"
    r"|(\d+(?:[.,]\d+)?)\s*(billion|million|bn|mn|m)s?\s*(?:of\s+|d')?(?:usd|dollars?|eur|euros?|pounds?|francs?|gbp|chf)"
)
_MONEY_SCALE = {"billion": 1e9, "bn": 1e9, "b": 1e9, "million": 1e6, "mn": 1e6, "mln": 1e6, "m": 1e6}
# Currency marks ASCII folding drops, spelled as the codes _MONEY reads.
_CURRENCY_MARKS = {"€": " eur ", "£": " gbp ", "₹": " inr "}


def _spell_currency_marks(text: str) -> str:
    for mark, code in _CURRENCY_MARKS.items():
        text = text.replace(mark, code)
    return text


def is_doc_page(url_key: str, own_hosts: list[str]) -> bool:
    """Whether the page at ``url_key`` (a :func:`shown_url_key`) cannot back an item: an integration page, or a
    documentation page on a host none of ``own_hosts`` (the company's domain labels) is part of."""
    host, _, path = url_key.partition("/")
    if _INTEGRATION_PATH.search("/" + path):
        return True
    documentation = host.startswith(_DOC_HOST_PREFIXES) or bool(_DOC_PATH.search("/" + path))
    return documentation and not any(h in host for h in own_hosts)


# Where each prompt template of the single-company families puts the company, tried in order; "{c}" is the company.
_PROMPT_COMPANY_CUES = tuple(
    re.compile(cue.replace("{c}", r"(?P<c>[^?:;]+?)"))
    for cue in (
        r"Account research on {c}\. ",
        r"Doing account research on {c}\. ",
        r"who uses .+? inside {c}\. ",
        r"subsidiaries of {c} (?:for|use) ",
        r"I'm working the {c} group\. ",
        r"the companies {c} owns\. ",
        r"^{c} owns several businesses",
        r"Has {c} made any acquisitions",
        r"M&A activity at {c}\. ",
        r"List the companies {c} bought",
        r"Which companies has {c} acquired",
        r"Who has {c} acquired",
        r"Before my call with {c}: ",
        r"(?:tools|platforms) {c} uses as of",
        r"stack at {c}(?:\. | as of)",
        r"What does {c} use internally",
        r"What's {c}'s ",
        r"(?:tools|platforms) does {c} use, as of",
        r"Before I reach out to {c}: ",
        r"whether {c} uses ",
        r"Does {c} use ",
        r"Working the {c} account",
        r"Quick check on {c}\. ",
        r"I'm prospecting {c}\. ",
    )
)
# Where a tech_presence prompt puts the product, tried in order.
_PROMPT_TECH_CUES = tuple(
    re.compile(cue.replace("{t}", r"(?P<t>[^?:;]+?)"))
    for cue in (
        r" uses {t} internally",
        r"are they an? {t} shop",
        r" use {t} for its own work",
        r"Do they run {t} in-house",
        r"Is {t} part of their stack",
        r"Do they use {t} themselves",
        r"in place of {t}(?:\.|,| is)",
    )
)


def prompt_company(prompt: str | None) -> tuple[str, str] | None:
    """(name, domain or "") of the company a single-company prompt asks about, read by the templates' cues; None when
    no cue matches."""
    for cue in _PROMPT_COMPANY_CUES:
        match = cue.search(prompt or "")
        if match:
            name = match.group("c").strip()
            domain = _PROMPT_DOMAIN.search(name)
            if domain:
                return name[: domain.start()].strip(), domain.group(1)
            return name, ""
    return None


def prompt_tech(prompt: str | None) -> str | None:
    """The product a tech_presence prompt asks about, read by the templates' cues; None when no cue matches."""
    for cue in _PROMPT_TECH_CUES:
        match = cue.search(prompt or "")
        if match:
            return match.group("t").strip()
    return None


def prompt_amount_floor(prompt: str | None) -> float | None:
    """The first dollar amount the prompt states ("at least $150 million"), the floor a funding screen sets."""
    amounts = text_amounts(prompt or "")
    return amounts[0] if amounts else None


def text_amounts(text: str) -> list[float]:
    """Every amount ``text`` writes with a currency mark and a million or billion unit, as a plain number in that
    currency."""
    out = []
    for m in _MONEY.finditer(_fold_text(_spell_currency_marks(text))):
        number, unit = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        # A lone comma followed by one or two digits is a decimal comma ("12,5 millions").
        decimal = number.count(",") == 1 and len(number.split(",")[1]) < 3
        try:
            value = float(number.replace(",", ".") if decimal else number.replace(",", ""))
        except ValueError:
            # A range whose dash the folding dropped ("$1.5-1.8 billion" read as "1.51.8") names no single amount.
            continue
        out.append(value * _MONEY_SCALE[unit])
    return out


_MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
_MONTH_NUMBER = {**{m: i for i, m in enumerate(_MONTHS, 1)}, **{m[:3]: i for i, m in enumerate(_MONTHS, 1)}, "sept": 9}
_MONTH_WORD = "|".join(sorted(_MONTH_NUMBER, key=len, reverse=True))
# A month a text writes with its year: "October 14, 2026", "14 Oct 2026", "Oct. 2026", "2026-10-14".
_TEXT_MONTH = re.compile(
    rf"(?<![a-z])({_MONTH_WORD})\.?\s+(?:\d{{1,2}}(?:st|nd|rd|th)?,?\s+)?((?:19|20)\d{{2}})(?!\d)"
    r"|(?<!\d)((?:19|20)\d{2})-(\d{2})(?:-\d{2})?(?!\d)"
)
# The date window of a funding or M&A prompt: "in October 2026", "between 1 June and 31 July 2025", "between
# 1 December 2025 and 31 January 2026", or the builder's ISO "between 2026-01-01 and 2026-12-03".
_PROMPT_IN_MONTH = re.compile(rf"\bin ({_MONTH_WORD}) ((?:19|20)\d{{2}})\b")
_PROMPT_BETWEEN = re.compile(
    rf"\bbetween (?:\d{{1,2}} )?({_MONTH_WORD})(?: ((?:19|20)\d{{2}}))? and (?:\d{{1,2}} )?({_MONTH_WORD}) "
    r"((?:19|20)\d{2})\b"
)
_PROMPT_BETWEEN_ISO = re.compile(r"\bbetween ((?:19|20)\d{2})-(\d{2})-\d{2} and ((?:19|20)\d{2})-(\d{2})-\d{2}\b")
_PROMPT_HQ = re.compile(
    r"\bheadquartered in (?:the )?([a-z][a-z .]*?)(?= that\b| which\b| who\b| announced\b|[,.?;:])"
)
_SERIES_LETTERS = "abcdefghij"
_PROMPT_SERIES = re.compile(r"\bseries ([a-j])( or later)?\b")
_PROMPT_SEED = re.compile(r"\b(?:pre-?)?seed\b")
_TEXT_SERIES = re.compile(r"(?<![a-z])series[\s-]+([a-z])(?![a-z0-9])")
_US_STATES = (
    "alabama|alaska|arizona|arkansas|california|colorado|connecticut|delaware|florida|georgia|hawaii|idaho|illinois|"
    "indiana|iowa|kansas|kentucky|louisiana|maine|maryland|massachusetts|michigan|minnesota|mississippi|missouri|"
    "montana|nebraska|nevada|new hampshire|new jersey|new mexico|new york|north carolina|north dakota|ohio|oklahoma|"
    "oregon|pennsylvania|rhode island|south carolina|south dakota|tennessee|texas|utah|vermont|virginia|washington|"
    "west virginia|wisconsin|wyoming"
)
# What a text may write for each country a funding prompt names as the headquarters: the name, the adjective, and
# the cities and regions start-ups there most often give as their base. A bare "US" or "UK" is left out: the text is
# matched in lower case, where "us" is a pronoun.
_HQ_PLACES = {
    "united states": "united states|u.s.|u.s.a.|usa|american|"
    + _US_STATES
    + "|san francisco|bay area|silicon valley|new york|nyc|boston|seattle|austin|los angeles|chicago|palo alto|"
    "menlo park|mountain view|san jose|san diego|denver|miami|atlanta|cambridge, ma|brooklyn|manhattan|"
    "washington, d.c.|redwood city|sunnyvale|santa clara|pittsburgh|philadelphia|salt lake city|boulder|dallas|houston",
    "united kingdom": "united kingdom|u.k.|britain|british|england|scotland|scottish|wales|welsh|"
    "northern ireland|london|manchester|edinburgh|cambridge, uk|oxford|bristol|glasgow|leeds|birmingham",
    "india": "india|indian|bengaluru|bangalore|mumbai|delhi|new delhi|gurugram|gurgaon|noida|hyderabad|pune|chennai",
    "france": "france|french|paris|lyon|marseille|toulouse|nantes|lille|bordeaux|grenoble",
    "germany": "germany|german|berlin|munich|munchen|hamburg|frankfurt|cologne|koln|stuttgart|dusseldorf|leipzig",
    "canada": "canada|canadian|toronto|montreal|vancouver|ottawa|calgary|waterloo|edmonton|quebec|ontario|"
    "british columbia|alberta",
    "japan": "japan|japanese|tokyo|osaka|kyoto|yokohama|fukuoka|nagoya",
    "switzerland": "switzerland|swiss|zurich|geneva|lausanne|basel|bern|zug|lugano",
    "australia": "australia|australian|sydney|melbourne|brisbane|perth|adelaide|canberra",
    "netherlands": "netherlands|dutch|holland|amsterdam|rotterdam|utrecht|eindhoven|the hague|delft",
    "south korea": "south korea|korea|korean|seoul|busan|pangyo",
    "israel": "israel|israeli|tel aviv|jerusalem|haifa|herzliya",
    "singapore": "singapore|singaporean",
    "italy": "italy|italian|milan|rome|turin|bologna",
    "china": "china|chinese|beijing|shanghai|shenzhen|hangzhou|guangzhou|suzhou",
    "spain": "spain|spanish|madrid|barcelona|valencia|seville|malaga",
    "united arab emirates": "united arab emirates|uae|u.a.e.|emirati|dubai|abu dhabi|sharjah",
    "sweden": "sweden|swedish|stockholm|gothenburg|malmo",
    "denmark": "denmark|danish|copenhagen|aarhus",
}


@dataclass
class _PromptFilters:
    """The filters a funding or M&A prompt states that a shown text can show, read from the prompt's wording:
    ``months`` the (year, month) pairs of its date window, ``years`` the years it names (the fallback when no window
    parses), ``place`` the pattern for its headquarters country, ``series`` the round letters it admits, ``seed``
    whether it asks for a seed round. A filter the prompt does not state is None or empty and always met."""

    months: frozenset[tuple[int, int]] = frozenset()
    years: tuple[str, ...] = ()
    place: re.Pattern[str] | None = None
    series: frozenset[str] = frozenset()
    seed: bool = False

    @classmethod
    def parse(cls, prompt: str | None) -> "_PromptFilters":
        text = _fold_text(prompt or "")
        months: list[tuple[int, int]] = []
        window = _PROMPT_BETWEEN.search(text)
        iso = _PROMPT_BETWEEN_ISO.search(text)
        single = _PROMPT_IN_MONTH.search(text)
        if window:
            end = (int(window.group(4)), _MONTH_NUMBER[window.group(3)])
            start = (int(window.group(2) or end[0]), _MONTH_NUMBER[window.group(1)])
            months = _month_range(start, end)
        elif iso:
            months = _month_range((int(iso.group(1)), int(iso.group(2))), (int(iso.group(3)), int(iso.group(4))))
        elif single:
            months = [(int(single.group(2)), _MONTH_NUMBER[single.group(1)])]
        hq = _PROMPT_HQ.search(text)
        place = _HQ_PLACES.get(hq.group(1).strip()) if hq else None
        series = _PROMPT_SERIES.search(text)
        letters = ""
        if series:
            # "Series D or later" admits D and every later letter.
            first = _SERIES_LETTERS.index(series.group(1))
            letters = _SERIES_LETTERS[first:] if series.group(2) else series.group(1)
        return cls(
            frozenset(months),
            tuple(dict.fromkeys(_YEAR.findall(text))),
            re.compile(rf"(?<![a-z0-9])(?:{'|'.join(re.escape(p) for p in place.split('|'))})(?![a-z0-9])")
            if place
            else None,
            frozenset(letters),
            # "any equity stage from pre-seed onward" names seed without asking for it.
            bool(_PROMPT_SEED.search(text)) and not series and "equity" not in text,
        )

    def dated(self, text: str) -> bool:
        """Whether ``text`` writes a date inside the window: a month of it with its year, or, when the window covers
        whole calendar years, just one of those years. Without a window, a year the prompt names."""
        if not self.months:
            return not self.years or any(re.search(rf"(?<!\d){y}(?!\d)", text) for y in self.years)
        years = {y for y, _ in self.months}
        if all((y, m) in self.months for y in years for m in range(1, 13)):
            return any(int(y) in years for y in _YEAR.findall(text))
        for m in _TEXT_MONTH.finditer(text):
            year, month = (m.group(2), _MONTH_NUMBER[m.group(1)]) if m.group(1) else (m.group(3), int(m.group(4)))
            if (int(year), month) in self.months:
                return True
        return False

    def staged(self, text: str) -> bool:
        """Whether ``text`` writes a round of a stage the prompt admits."""
        if self.series:
            return any(m.group(1) in self.series for m in _TEXT_SERIES.finditer(text))
        return not self.seed or bool(_PROMPT_SEED.search(text))

    def met_near(self, text: str, item: list[re.Pattern[str]]) -> bool:
        """Whether each filter is met within PROMPT_FILTER_WINDOW characters of some mention of the item in ``text``."""
        spans = [m.span() for p in item for m in p.finditer(text)]
        near = [text[max(0, s - PROMPT_FILTER_WINDOW) : e + PROMPT_FILTER_WINDOW] for s, e in spans]
        checks = [self.dated, self.staged] + ([self.place.search] if self.place else [])
        return bool(near) and all(any(check(part) for part in near) for check in checks)


@functools.lru_cache(maxsize=1024)
def _prompt_filters(prompt: str) -> _PromptFilters:
    return _PromptFilters.parse(prompt)


def _month_range(start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
    """The (year, month) pairs from ``start`` to ``end``, both included."""
    out, (y, m) = [], start
    while (y, m) <= end and len(out) < 120:
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


@dataclass
class _Shown:
    """An episode's evidence folded for matching: URL key -> folded texts, job-posting URL key -> company, and
    job-posting URL key -> job title."""

    pages: dict[str, list[str]]
    url_company: dict[str, str]
    board_calls: list[BoardCall]
    own_hosts: list[str] = field(default_factory=list)
    url_title: dict[str, str] = field(default_factory=dict)

    @classmethod
    def build(cls, evidence: EpisodeEvidence, currency_marks: bool = False) -> "_Shown":
        """``currency_marks``: spell the €, £ and ₹ marks folding would drop as the currency codes they stand for."""
        spell = _spell_currency_marks if currency_marks else str
        pages: dict[str, list[str]] = {}
        for url, texts in evidence.texts.items():
            pages.setdefault(shown_url_key(url), []).extend(_fold_text(_URL_IN_TEXT.sub(" ", spell(t))) for t in texts)
        return cls(pages, dict(evidence.url_company), list(evidence.board_calls), url_title=dict(evidence.url_title))

    def cited(self, urls: list[str]) -> list[tuple[str, str]]:
        """(url key, text) for each shown text under one of ``urls``."""
        keys = dict.fromkeys(shown_url_key(u) for u in urls)
        return [(k, t) for k in keys for t in self.pages.get(k, [])]

    def all(self) -> list[tuple[str, str]]:
        return [(k, t) for k, texts in self.pages.items() for t in texts]


def _patterns(forms: list[str]) -> list[re.Pattern[str]]:
    return [p for p in (_name_pattern(f) for f in dict.fromkeys(forms) if f) if p]


def _item_forms(name: str, entity: Any = None) -> list[str]:
    """The spellings a text may name an item by: the gold entity's (when matched) and the reply's own, each with the
    forms ``_ALIASES`` treats as the same product."""
    forms = [f for part in _paren_aliases(name) for f in _product_forms(part)]
    return forms + (_product_forms(entity) if entity is not None else [])


def _company_forms(name: str, domain: str = "") -> list[str]:
    """A company's name, its first word when that has 4+ letters, its domain and the domain's first label."""
    forms = [name, domain, domain.split(".")[0] if len(domain.split(".")[0]) >= 4 else ""]
    words = normalize_name(name).split()
    if len(words) > 1 and len(words[0]) >= 4:
        forms.append(words[0])
    return [f for f in forms if f]


def _mentions(text: str, patterns: list[re.Pattern[str]]) -> bool:
    return any(p.search(text) for p in patterns)


def _amount_near(text: str, amount: float, item: list[re.Pattern[str]]) -> bool:
    """Whether ``text`` writes an amount within FUNDING_BACKING_RATIO of ``amount`` no more than
    AMOUNT_NEAR_COMPANY_WINDOW characters from a mention of the item."""
    spans = [m.span() for p in item for m in p.finditer(text)]
    for m in _MONEY.finditer(text):
        if not any(1 / FUNDING_BACKING_RATIO <= a / amount <= FUNDING_BACKING_RATIO for a in text_amounts(m.group(0))):
            continue
        if any(
            m.start() - end <= AMOUNT_NEAR_COMPANY_WINDOW and start - m.end() <= AMOUNT_NEAR_COMPANY_WINDOW
            for start, end in spans
        ):
            return True
    return False


def _backing(
    shown: _Shown,
    texts: list[tuple[str, str]],
    item: list[re.Pattern[str]],
    also: list[list[re.Pattern[str]]],
    company: list[re.Pattern[str]] | None = None,
) -> bool:
    """Whether one of ``texts`` that :func:`is_doc_page` does not rule out names the item and each pattern group in
    ``also``, and the company (by name, or by being a posting a job-board call for it listed) when ``company`` is
    given."""
    for key, text in texts:
        if is_doc_page(key, shown.own_hosts):
            continue
        if not _mentions(text, item) or not all(_mentions(text, group) for group in also):
            continue
        if company is None or _mentions(text, company):
            return True
        listed_for = shown.url_company.get(key)
        if listed_for and _mentions(_fold_text(listed_for), company):
            return True
    return False


@dataclass
class _Item:
    """One listed item under evidence_credit: ``earned`` is the gold credit it takes before the support factor (0 for
    an item gold does not hold), ``gold`` whether it matched a gold item, ``ignored`` a grey or otherwise unscored one."""

    name: str
    gold: bool
    supported: bool
    earned: float = 0.0
    violates: bool = False
    ignored: bool = False
    neutral: bool = False
    """A backed extra that costs nothing in precision (grade's ``neutral_backed_extras``)."""


def _evidence_list_score(
    items: list[_Item],
    denominator: int,
    quality: float | None = None,
    unbacked_credit: float = EVIDENCE_UNSUPPORTED_CREDIT,
    gold_gated_share: bool = False,
) -> GradeResult:
    """EVIDENCE_SHARE_WEIGHT x share of scored items backed and inside the prompt's filter + the rest x quality x
    precision. quality defaults to the support-weighted recall over ``denominator`` gold items, where an unbacked gold
    item earns ``unbacked_credit``; precision is matched / (matched + unbacked extras + filter breakers +
    EVIDENCE_SUPPORTED_EXTRA_WEIGHT x backed extras), where a backed extra marked ``neutral`` costs 0. Under
    ``gold_gated_share`` the share is 0 unless at least one item matched gold."""
    scored = [it for it in items if not it.ignored]
    matched = [it for it in scored if it.gold and not it.violates]
    violating = [it for it in scored if it.violates]
    extras = [it for it in scored if not it.gold and not it.violates]
    backed_extras = sum(it.supported for it in extras)
    neutral_extras = sum(it.supported and it.neutral for it in extras)
    unbacked_extras = len(extras) - backed_extras
    if quality is None:
        earned = sum(it.earned * (1.0 if it.supported else unbacked_credit) for it in matched)
        quality = min(1.0, earned / denominator) if denominator else 1.0
    cost = len(violating) + unbacked_extras + EVIDENCE_SUPPORTED_EXTRA_WEIGHT * (backed_extras - neutral_extras)
    kept = max(len(matched), 1)
    precision = kept / (kept + cost) if matched or not denominator else 0.0
    backed = [it for it in scored if it.supported and not it.violates]
    share = len(backed) / len(scored) if scored and (matched or not gold_gated_share) else 0.0
    score = EVIDENCE_SHARE_WEIGHT * share + (1 - EVIDENCE_SHARE_WEIGHT) * quality * precision
    return GradeResult(
        score,
        {
            "evidence": {
                "listed": len(scored),
                "supported_items": len(backed),
                "supported_gold": sum(it.supported for it in matched),
                "unsupported_gold": sum(not it.supported for it in matched),
                "supported_extras": backed_extras,
                "neutral_extras": neutral_extras,
                "unsupported_extras": unbacked_extras,
                "filter_violations": len(violating),
                "share": share,
                "quality": quality,
                "precision": precision,
            },
            "items": [vars(it) for it in items],
        },
    )


@dataclass
class _EvidenceTask:
    """What an evidence rule reads besides the reply and the gold."""

    shown: _Shown
    prompt: str | None
    hiring_near_credit: float = HIRING_RANK_NEAR_CREDIT
    neutral_extras: bool = False
    """Backed extras cost nothing in precision (set for the rules grade's ``neutral_backed_extras`` names)."""
    neutral_extra_backing: str = "named"
    """Which backed extras ``neutral_extras`` frees (:data:`NEUTRAL_EXTRA_BACKINGS`)."""
    gold_gated_share: bool = False
    """The share term counts only when the reply matches a gold item (set for the rules grade's ``gold_gated_share``
    names)."""
    unbacked_gold_credit: float = EVIDENCE_UNSUPPORTED_CREDIT
    """Recall credit of a matched gold item no shown text backs (grade's ``team_unbacked_gold_credit`` for team_tech)."""
    amount_near_company: bool = False
    """A backing amount must sit within AMOUNT_NEAR_COMPANY_WINDOW characters of the company's name (set for the rules
    grade's ``amount_near_company`` names, whose ``shown`` also spells currency marks)."""
    count_near_shown: bool = False
    """A hiring count is backed only near a count shown for that company (set for the rules grade's
    ``count_near_shown`` names)."""

    def prompt_years(self) -> list[str]:
        """The four-digit years the prompt writes."""
        return list(dict.fromkeys(_YEAR.findall(self.prompt or "")))

    def dated(self, text: str) -> bool:
        """Whether ``text`` writes a year the prompt names; true when the prompt names none."""
        years = self.prompt_years()
        return not years or any(re.search(rf"(?<!\d){y}(?!\d)", text) for y in years)

    def meets_prompt(self, text: str, item: list[re.Pattern[str]]) -> bool:
        """Whether ``text`` shows the item inside the prompt's filters as ``neutral_extra_backing`` reads them: under
        "prompt_filters" each filter met near a mention of the item (:meth:`_PromptFilters.met_near`), under "dated"
        a year the prompt names anywhere in it."""
        if self.neutral_extra_backing == "prompt_filters":
            return _prompt_filters(self.prompt or "").met_near(text, item)
        return self.dated(text)

    def company_patterns(self, fallback: str = "") -> list[re.Pattern[str]] | None:
        """Patterns for the company the prompt asks about (``fallback`` when no template cue finds one), and the
        company's host labels set on ``shown`` for :func:`is_doc_page`."""
        found = prompt_company(self.prompt) or ((fallback, "") if fallback else None)
        if not found or not found[0]:
            return None
        name, domain = found
        hosts = [domain.split(".")[0], normalize_name(name).replace(" ", "")]
        self.shown.own_hosts = [h for h in hosts if len(h) >= 3]
        return _patterns(_company_forms(name, domain))


def _evidence_funding_screen(pred: dict[str, Any], gold: dict[str, Any], task: _EvidenceTask) -> GradeResult:
    """A listed company earns, per gold round it matches, funding_screen's 0.5 + 0.5 if the amount is within 15%; it is
    backed when one shown text names it and an amount within FUNDING_BACKING_RATIO of the one it states (under
    ``amount_near_company``, written near the name); a stated amount under the prompt's floor breaks the prompt's
    filter."""
    rounds = gold.get("rounds")
    if not isinstance(rounds, list):
        raise ValueError("funding_screen gold needs a 'rounds' list")
    if not isinstance(pred.get("companies"), list):
        return GradeResult(0.0, {"error": "reply has no 'companies' list"}, "missing companies")
    floor = prompt_amount_floor(task.prompt)
    texts = task.shown.all()
    items: list[_Item] = []
    credited: set[int] = set()
    for name, entry in _screen_entries(pred, "companies", FUNDING_SCREEN_MAX_LISTED):
        hits = [
            i for i, r in enumerate(rounds) if _entity_match(name, r) or _entity_match(_strip_glued_domain(name, r), r)
        ]
        stated = to_number(entry.get("amount_usd"))
        g_amount = to_number(rounds[hits[0]].get("amount_usd")) if hits else None
        amount = _as_millions(stated, g_amount if hits else 1e6) if stated is not None else None
        # A company listed again earns no round a first entry took and counts as an extra.
        fresh = [i for i in hits if i not in credited]
        credited.update(fresh)
        earned = sum(
            0.5 + 0.5 * _within(amount, g, FUNDING_SCREEN_TOLERANCE)
            for g in (to_number(rounds[i].get("amount_usd")) for i in fresh)
            if g is not None
        )
        forms = _patterns(_item_forms(name, rounds[hits[0]] if hits else None))
        backing = [
            t
            for _, t in texts
            if amount
            and _mentions(t, forms)
            and (
                _amount_near(t, amount, forms)
                if task.amount_near_company
                else any(1 / FUNDING_BACKING_RATIO <= a / amount <= FUNDING_BACKING_RATIO for a in text_amounts(t))
            )
        ]
        violates = floor is not None and amount is not None and amount < floor
        neutral = task.neutral_extras and (
            task.neutral_extra_backing == "named" or any(task.meets_prompt(t, forms) for t in backing)
        )
        items.append(_Item(name, bool(fresh), bool(backing), earned, violates, neutral=neutral))
    return _evidence_list_score(
        items, min(len(rounds), FUNDING_SCREEN_MAX_LISTED), gold_gated_share=task.gold_gated_share
    )


def _evidence_mna_screen(pred: dict[str, Any], gold: dict[str, Any], task: _EvidenceTask) -> GradeResult:
    """A listed target is backed when one shown text names it and the acquirer the prompt names."""
    targets = gold.get("targets")
    if not isinstance(targets, list):
        raise ValueError("mna_screen gold needs a 'targets' list")
    if not isinstance(pred.get("targets"), list):
        return GradeResult(0.0, {"error": "reply has no 'targets' list"}, "missing targets")
    acquirer = task.company_patterns() or []
    texts = task.shown.all()
    taken: set[int] = set()
    items = []
    for name, _ in _screen_entries(pred, "targets", MNA_SCREEN_MAX_LISTED):
        i = _match_index(name, targets, taken)
        if i is not None:
            taken.add(i)
        forms = _patterns(_item_forms(name, targets[i] if i is not None else None))
        supported = _backing(task.shown, texts, forms, [acquirer] if acquirer else [])
        neutral = task.neutral_extras and (
            task.neutral_extra_backing == "named"
            or _backing(
                task.shown,
                [(k, t) for k, t in texts if task.meets_prompt(t, forms)],
                forms,
                [_without_and_co(acquirer, task.prompt)] if acquirer else [],
            )
        )
        items.append(_Item(name, i is not None, supported, 1.0 if i is not None else 0.0, neutral=neutral))
    return _evidence_list_score(items, min(len(targets), MNA_SCREEN_MAX_LISTED))


def _without_and_co(patterns: list[re.Pattern[str]], prompt: str | None) -> list[re.Pattern[str]]:
    """``patterns`` where a match followed by "& Co" or "and Co" does not count, unless the prompt's company is written
    so: the bare first word of "Merck Group" must not back a deal "Merck & Co" made."""
    found = prompt_company(prompt)
    if found and _AND_CO.search(_fold_text(found[0])):
        return patterns
    return [re.compile(p.pattern + r"(?!" + _AND_CO.pattern + r")") for p in patterns]


def _team_words_shown(name: str, company: str, text: str) -> bool:
    """Whether every word of the team name outside brackets, normalised as team_tech_norm does, is in ``text``."""
    words = team_name_norm_tokens(_NORM_BRACKET.sub(" ", name), company)
    return bool(words) and set(words) <= set(_norm_words(text))


def _is_cited_title(name: str, urls: list[str], shown: _Shown) -> bool:
    """Whether ``name`` is, up to case, accents, punctuation and spacing, the job title of a posting it cites: a role,
    not a team, even though the posting names it beside the technology."""
    words = re.findall(r"[a-z0-9]+", _fold_text(name))
    titles = (shown.url_title.get(shown_url_key(u)) for u in urls)
    return bool(words) and any(re.findall(r"[a-z0-9]+", _fold_text(t)) == words for t in titles if t)


def _team_tech_patterns(tech_name: str) -> list[re.Pattern[str]]:
    """The forms a page may name a team_tech task's technology by: :func:`_item_forms` and ``_TEAM_TECH_SHORT_FORMS``."""
    if not tech_name:
        return []
    return _patterns(_item_forms(tech_name) + list(_TEAM_TECH_SHORT_FORMS.get(normalize_name(tech_name), ())))


def _evidence_team_tech(
    pred: dict[str, Any], gold: dict[str, Any], task: _EvidenceTask, normalised: bool
) -> GradeResult:
    """A listed team is backed when a URL it cites was shown and that text names the technology (by a form
    :func:`_item_forms` or ``_TEAM_TECH_SHORT_FORMS`` gives), the company (or is a posting a job-board call for it
    listed) and every word of the team's name, and the name is not the job title of a posting it cites; a second name
    for a gold team already found counts as an extra."""
    base = _grade_team_tech(pred, gold, normalised)
    if base.error:
        return base
    yes, grey = gold["yes"], gold.get("grey") or []
    company = str(gold.get("company") or "")
    tech = _team_tech_patterns(str(gold.get("tech") or ""))
    company_p = task.company_patterns(company) or []
    listed = _listed(pred, "teams")[:TEAM_MAX_LISTED]
    names = [_item_name(item) for item in listed]
    matched, _ = _team_matches(names, yes, company, normalised)
    items = []
    for pos, (item, name) in enumerate(zip(listed, names, strict=True)):
        if not name:
            continue
        i = matched.get(pos)
        grey_hit = i is None and any(
            _team_match(name, g, company) or (normalised and team_name_norm_tier(name, g, company) is not None)
            for g in grey
        )
        urls = _item_evidence_urls(item)
        texts = task.shown.cited(urls)
        supported = (
            not _is_cited_title(name, urls, task.shown)
            and any(_team_words_shown(name, company, t) for _, t in texts)
            and _backing(task.shown, texts, tech, [], company_p)
        )
        items.append(_Item(name, i is not None, supported, 1.0 if i is not None else 0.0, ignored=grey_hit))
    return _evidence_list_score(
        items,
        min(len(yes), TEAM_MAX_LISTED),
        unbacked_credit=task.unbacked_gold_credit,
        gold_gated_share=task.gold_gated_share,
    )


def _evidence_open_stack(pred: dict[str, Any], gold: dict[str, Any], task: _EvidenceTask) -> GradeResult:
    """A listed product is backed when a URL it cites was shown, is not a documentation or integration page, and its
    text names the product and the company; a grey product is not scored, and the prior rescaling does not apply."""
    if not isinstance(gold.get("yes"), list):
        raise ValueError("open_stack gold needs a 'yes' list")
    if not isinstance(pred.get("technologies"), list):
        return GradeResult(0.0, {"error": "reply has no 'technologies' list"}, "missing technologies")
    yes, grey = gold["yes"], gold.get("grey") or []
    company = task.company_patterns()
    taken: set[int] = set()
    items = []
    for item in _listed(pred, "technologies"):
        name = _item_name(item)
        if not name:
            continue
        i = _match_index(name, yes, taken)
        if i is not None:
            taken.add(i)
        entity = yes[i] if i is not None else next((g for g in grey if _entity_match(name, g)), None)
        texts = task.shown.cited(_item_evidence_urls(item))
        supported = _backing(task.shown, texts, _patterns(_item_forms(name, entity)), [], company)
        ignored = i is None and entity is not None
        items.append(_Item(name, i is not None, supported, 1.0 if i is not None else 0.0, ignored=ignored))
    return _evidence_list_score(items, len(yes))


def _evidence_subsidiary_v2(pred: dict[str, Any], gold: dict[str, Any], task: _EvidenceTask) -> GradeResult:
    """subsidiary_tech_v2's 0.4 x named recall + 0.6 x uses F1, with a named subsidiary backed when a shown text names it
    and the parent, and a "uses" backed when one names it and the technology; an unbacked one counts
    EVIDENCE_UNSUPPORTED_CREDIT in each. Names gold does not hold or list as another child are extras."""
    active = gold.get("active")
    if not isinstance(active, list):
        raise ValueError("subsidiary_tech_v2 gold needs an 'active' list")
    if not isinstance(pred.get("subsidiaries"), list):
        return GradeResult(0.0, {"error": "reply has no 'subsidiaries' list"}, "missing subsidiaries")
    others = _names(gold.get("other_children"))
    parent = task.company_patterns(str(gold.get("parent") or "")) or []
    tech = _patterns(_item_forms(str(gold.get("tech") or "")))
    texts = task.shown.all()
    labels = [str(a.get("label", "")).strip().lower() for a in active]
    taken: set[int] = set()
    items = []
    named = tp = 0.0
    fp = tp_n = 0
    for item in _listed(pred, "subsidiaries")[:SUBSIDIARY_V2_MAX_LISTED]:
        name = _item_name(item)
        if not name:
            continue
        i = _match_index(name, active, taken)
        forms = _patterns(_item_forms(name, active[i] if i is not None else None))
        supported = _backing(task.shown, texts, forms, [parent] if parent else [])
        factor = 1.0 if supported else EVIDENCE_UNSUPPORTED_CREDIT
        if i is None:
            items.append(_Item(name, False, supported, ignored=_in(name, others)))
            continue
        taken.add(i)
        named += factor
        if to_bool(item.get("uses")) if isinstance(item, dict) else False:
            if labels[i] == "yes":
                tp_n += 1
                tp += 1.0 if _backing(task.shown, texts, forms, [tech]) else EVIDENCE_UNSUPPORTED_CREDIT
            elif labels[i] == "no":
                fp += 1
        items.append(_Item(name, True, supported, 1.0))
    n_yes = min(sum(lab == "yes" for lab in labels), SUBSIDIARY_V2_MAX_LISTED)
    precision = tp / (tp_n + fp) if tp_n + fp else (1.0 if not n_yes else 0.0)
    recall = tp / n_yes if n_yes else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    named_recall = named / min(len(active), SUBSIDIARY_V2_MAX_LISTED) if active else 1.0
    return _evidence_list_score(items, len(active), quality=0.4 * named_recall + 0.6 * f1)


def _posting_counts(mine: list[BoardCall], window: tuple[str, str] | None) -> set[int]:
    """The number of distinct postings ``mine`` listed, of those matching the keyword in the title, and of either inside
    the gold window."""
    jobs = {url: (day, title) for c in mine for url, day, title in c.jobs}
    sets = [list(jobs.values()), [j for j in jobs.values() if j[1]]]
    if window:
        sets += [[j for j in s if j[0] and window[0] <= j[0] <= window[1]] for s in list(sets)]
    return {len(s) for s in sets}


def _hiring_figures(calls: list[BoardCall], entity: Any, window: tuple[str, str] | None) -> list[int]:
    """The figures the episode's job-board calls for ``entity`` showed: each headline figure, and the number of
    distinct postings listed, of those matching the keyword in the title, and of either inside the gold window."""
    mine = [c for c in calls if any(_entity_match(n, entity) for n in c.names)]
    if not mine:
        return []
    return sorted({f for c in mine for f in c.figures} | _posting_counts(mine, window))


def _query_counts(calls: list[BoardCall], entity: Any, window: tuple[str, str] | None) -> list[int]:
    """The counts count_near_shown backs a stated count with, from the episode's job-board calls for ``entity``: each
    match total a call returned (matched, matched_any, matched_title, matched_function), each of those fields summed
    over the distinct queries that returned it, as a reply that splits a function into several keywords adds them, and
    the distinct-posting counts of :func:`_posting_counts` other than 0. Board totals and per-department or per-team
    counts stay out: they do not count the roles the call asked for, and their many small figures would back a
    guess."""
    mine = [c for c in calls if any(_entity_match(n, entity) for n in c.names)]
    if not mine:
        return []
    by_field: dict[str, dict[str, int]] = {}
    for c in mine:
        for name, value in c.query_counts.items():
            by_field.setdefault(name, {})[c.query] = value
    counts = {v for per_query in by_field.values() for v in per_query.values()}
    counts |= {sum(per_query.values()) for per_query in by_field.values() if len(per_query) > 1}
    return sorted(counts | {n for n in _posting_counts(mine, window) if n})


def _near_shown(stated: float, shown: int) -> bool:
    """Whether ``stated`` is within COUNT_NEAR_SHOWN_RATIO of ``shown`` either way; only 0 is near a shown 0."""
    if shown == 0:
        return stated == 0
    return shown / COUNT_NEAR_SHOWN_RATIO <= stated <= shown * COUNT_NEAR_SHOWN_RATIO


def _evidence_hiring(pred: dict[str, Any], gold: dict[str, Any], task: _EvidenceTask, ranged: bool) -> GradeResult:
    """Per company: 0 when no job-board call of the episode resolved that company's board, or the stated count is above
    every figure those calls showed (with HIRING_FIGURE_TOLERANCE slack; under ``count_near_shown``, when it is not
    within COUNT_NEAR_SHOWN_RATIO of one of :func:`_query_counts`), else HIRING_BACKED_CREDIT + the rest x the
    count credit. Order is gated as hiring_order_gate "near" gates it, with both counts also backed: score = order
    weight x gated pair share + the rest x mean company credit; one count for every company scores 0."""
    parts = _hiring_rank_parts(pred, gold, ranged)
    if isinstance(parts, GradeResult):
        return parts
    pairs, agrees, credits, predicted, rows = parts
    window = gold.get("window")
    window = (str(window[0]), str(window[1])) if isinstance(window, list) and len(window) == 2 else None
    backed = []
    for c, p in zip(gold["counts"], predicted, strict=True):
        if task.count_near_shown:
            shown = _query_counts(task.shown.board_calls, c, window)
            backed.append(p is not None and any(_near_shown(p, f) for f in shown))
            continue
        figures = _hiring_figures(task.shown.board_calls, c, window)
        top = max(figures, default=None)
        backed.append(p is not None and top is not None and 0 <= p <= top + max(1.0, HIRING_FIGURE_TOLERANCE * top))
    ladder = [
        HIRING_BACKED_CREDIT + (1 - HIRING_BACKED_CREDIT) * cr if b else 0.0
        for cr, b in zip(credits, backed, strict=True)
    ]
    gated = [
        a and backed[hi] and backed[lo] and min(credits[hi], credits[lo]) >= task.hiring_near_credit
        for (hi, lo), a in zip(pairs, agrees, strict=True)
    ]
    order = sum(gated) / len(pairs) if pairs else None
    company_part = sum(ladder) / len(ladder)
    given = [p for p in predicted if p is not None]
    if len(predicted) > 1 and len(given) == len(predicted) and len(set(given)) == 1:
        score = 0.0
    elif order is None:
        score = company_part
    else:
        score = HIRING_RANK_ORDER_WEIGHT * order + (1 - HIRING_RANK_ORDER_WEIGHT) * company_part
    rows = [
        {**row, "credit": credits[i], "backed": backed[i], "evidence_credit": ladder[i]} for i, row in enumerate(rows)
    ]
    return GradeResult(
        score,
        {
            "order": {
                "gate": "near",
                "agreement": order,
                "pairs": len(pairs),
                "agreeing": sum(agrees),
                "gated": sum(gated),
                "count_credit_mean": sum(credits) / len(credits),
            },
            "counts": rows,
            "evidence": {
                "listed": len(given),
                "supported_items": sum(backed),
                "unsupported_extras": 0,
                "share": sum(backed) / len(backed),
            },
        },
    )


def _evidence_tech_presence(pred: dict[str, Any], gold: dict[str, Any], task: _EvidenceTask) -> GradeResult:
    """tech_presence_v2_chance with a right label worth 1 only when a URL the reply cites was shown and its text names
    the company (and, for "yes", the technology); otherwise EVIDENCE_UNSUPPORTED_CREDIT."""
    base = _grade_tech_presence_v2_chance(pred, gold)
    tech = gold.get("tech") or prompt_tech(task.prompt)
    texts = task.shown.cited(cited_urls(pred))
    company = task.company_patterns() or []
    also = [_patterns(_item_forms(tech))] if tech and to_yes_no(pred.get("answer")) == "yes" else []
    supported = bool(company) and _backing(task.shown, texts, company, also)
    if base.score == 1.0 and not supported:
        base.score = EVIDENCE_UNSUPPORTED_CREDIT
    base.breakdown["evidence"] = {"listed": 1, "supported_items": int(supported), "share": float(supported)}
    return base


def _evidence_list_qualification(pred: dict[str, Any], gold: dict[str, Any], task: _EvidenceTask) -> GradeResult:
    """list_qualification_v2_chance with a right label worth 1 only when a shown text names the company (and, for
    "uses", the technology), else LQ_UNSUPPORTED_CREDIT; "unknown" 0.5 and a wrong label 0 as before."""
    base = _grade_list_qualification_v2_chance(pred, gold)
    if base.error:
        return base
    companies = gold["companies"]
    tech = _patterns(_item_forms(str(gold.get("tech") or "")))
    texts = task.shown.all()
    supported_n = 0
    for c in base.breakdown["companies"]:
        if c["predicted"] != c["gold"]:
            continue
        entity = next(g for g in companies if _entity_label(g) == c["company"])
        forms = _patterns(_item_forms(c["company"], entity))
        also = [tech] if c["gold"] == "uses" else []
        c["supported"] = _backing(task.shown, texts, forms, also)
        supported_n += c["supported"]
        c["credit"] = 1.0 if c["supported"] else LQ_UNSUPPORTED_CREDIT
    per = base.breakdown["companies"]
    rates = {
        lab: sum(v) / len(v)
        for lab in ("uses", "does_not_use")
        if (v := [c["credit"] for c in per if c["gold"] == lab])
    }
    base.breakdown["class_rates"] = rates
    if len(rates) == 2:
        base.score = rates["uses"] + rates["does_not_use"] - 1.0
    else:
        base.score = 2 * (sum(c["credit"] for c in per) / len(per)) - 1.0 if per else 1.0
    base.breakdown["evidence"] = {
        "listed": len(per),
        "supported_items": supported_n,
        "share": supported_n / len(per) if per else 0.0,
    }
    return base


# The rules evidence_credit "on" changes, each with its evidence grader; every other rule grades as it does under "off".
EVIDENCE_RULES: dict[str, Callable[[dict[str, Any], dict[str, Any], _EvidenceTask], GradeResult]] = {
    "funding_screen": _evidence_funding_screen,
    "mna_screen": _evidence_mna_screen,
    "team_tech": lambda p, g, t: _evidence_team_tech(p, g, t, normalised=False),
    "team_tech_norm": lambda p, g, t: _evidence_team_tech(p, g, t, normalised=True),
    "open_stack": _evidence_open_stack,
    "open_stack_beyond_prior": _evidence_open_stack,
    "open_stack_prior_if_wrong": _evidence_open_stack,
    "open_stack_grounded": _evidence_open_stack,
    "open_stack_grounded_prior": _evidence_open_stack,
    "open_stack_grounded_named_prior": _evidence_open_stack,
    "subsidiary_tech_v2": _evidence_subsidiary_v2,
    "hiring_rank_tied": lambda p, g, t: _evidence_hiring(p, g, t, ranged=False),
    "hiring_rank_range_tied": lambda p, g, t: _evidence_hiring(p, g, t, ranged=True),
    "tech_presence_v2_chance": _evidence_tech_presence,
    "list_qualification_v2_chance": _evidence_list_qualification,
}


@dataclass(frozen=True)
class GradingRule:
    """``answer_keys`` are the keys that make a JSON object a reply under this rule, as the prompts name them; URL
    fields are left out, so the nested ``evidence_urls`` a truncated reply leaves behind is never read as an answer."""

    answer_keys: frozenset[str]
    grade: Callable[[dict[str, Any], dict[str, Any]], GradeResult]
    signed: bool = False
    """The score runs from -1 to 1 with chance at 0, and a reply that does not parse scores -1, never more than a
    guess."""


# Keyed by the task family; a row naming another rule in its ``grading_rule`` column is graded by that rule instead.
GRADING_RULES: dict[str, GradingRule] = {
    "tech_presence": GradingRule(frozenset({"answer"}), _grade_tech_presence),
    "category_stack": GradingRule(frozenset({"uses"}), _grade_uses_f1),
    "list_qualification": GradingRule(frozenset({"uses", "does_not_use", "unknown"}), _grade_uses_f1),
    "subsidiary_tech": GradingRule(frozenset({"uses"}), _grade_subsidiary),
    "hiring_signal": GradingRule(frozenset({"hiring", "approx_count"}), _grade_hiring),
    "funding_event": GradingRule(frozenset({"stage", "amount_usd", "announced", "lead_investors"}), _grade_funding),
    "mna_event": GradingRule(frozenset({"acquirer", "announced", "deal_value_usd", "acquisitions"}), _grade_mna),
    "firmographic": GradingRule(frozenset({"employees", "as_of", "hq_city", "hq_country"}), _grade_firmographic),
    "corporate_parent": GradingRule(frozenset({"is_subsidiary", "parent", "ultimate_parent"}), _grade_parent),
    "people_count": GradingRule(frozenset({"count", "basis", "larger", "counts"}), _grade_people),
    "tech_presence_v2": GradingRule(frozenset({"answer"}), _grade_tech_presence_v2),
    "open_stack": GradingRule(frozenset({"technologies"}), _grade_open_stack),
    "list_qualification_v2": GradingRule(frozenset({"companies"}), _grade_list_qualification_v2),
    "subsidiary_tech_v2": GradingRule(frozenset({"subsidiaries"}), _grade_subsidiary_v2),
    "team_tech": GradingRule(frozenset({"teams"}), _grade_team_tech),
    "hiring_rank": GradingRule(frozenset({"ranking"}), _grade_hiring_rank),
    "funding_screen": GradingRule(frozenset({"companies"}), _grade_funding_screen),
    "mna_screen": GradingRule(frozenset({"targets"}), _grade_mna_screen),
    "hiring_rank_range": GradingRule(frozenset({"ranking"}), _grade_hiring_rank_range),
    # Task set v3.2 rules, each named by a row's grading_rule and reading its family's reply shape.
    "tech_presence_v2_chance": GradingRule(frozenset({"answer"}), _grade_tech_presence_v2_chance, signed=True),
    "list_qualification_v2_chance": GradingRule(
        frozenset({"companies"}), _grade_list_qualification_v2_chance, signed=True
    ),
    "open_stack_beyond_prior": GradingRule(frozenset({"technologies"}), _grade_open_stack_beyond_prior),
    "hiring_rank_tied": GradingRule(frozenset({"ranking"}), _grade_hiring_rank_tied),
    "hiring_rank_range_tied": GradingRule(frozenset({"ranking"}), _grade_hiring_rank_range_tied),
    # team_tech with a second pass that matches team names after normalisation.
    "team_tech_norm": GradingRule(frozenset({"teams"}), _grade_team_tech_norm),
    # open_stack candidates (proposals; no task file names them). The grounded two read ``shown_urls`` through grade.
    "open_stack_prior_if_wrong": GradingRule(frozenset({"technologies"}), _grade_open_stack_prior_if_wrong),
    "open_stack_grounded": GradingRule(
        frozenset({"technologies"}), lambda pred, gold: _grade_open_stack_grounded(pred, gold, None)
    ),
    "open_stack_grounded_prior": GradingRule(
        frozenset({"technologies"}), lambda pred, gold: _grade_open_stack_grounded(pred, gold, None, prior=True)
    ),
    # Task set v3.5's open_stack rule; reads ``shown_texts`` through grade.
    "open_stack_grounded_named_prior": GradingRule(
        frozenset({"technologies"}), lambda pred, gold: _grade_open_stack_grounded_named(pred, gold, None)
    ),
}

# The rules hiring_order_gate switches, each with its grader that takes the gate.
HIRING_GATED_RULES: dict[str, Callable[[dict[str, Any], dict[str, Any], str, float], GradeResult]] = {
    "hiring_rank_tied": _grade_hiring_rank_tied,
    "hiring_rank_range_tied": _grade_hiring_rank_range_tied,
}


def _funding_progress(gold: dict[str, Any], shown: _Shown) -> float:
    """Share of gold rounds that a shown text names with an amount within FUNDING_BACKING_RATIO of the gold amount,
    written within AMOUNT_NEAR_COMPANY_WINDOW characters of the name, whether the reply lists the company or not."""
    rounds = gold.get("rounds")
    if not isinstance(rounds, list):
        raise ValueError("funding_screen gold needs a 'rounds' list")
    if not rounds:
        return 0.0
    texts = [t for _, t in shown.all()]
    found = 0
    for r in rounds:
        amount = to_number(r.get("amount_usd")) if isinstance(r, dict) else None
        forms = _patterns(_product_forms(r))
        found += bool(amount) and any(_mentions(t, forms) and _amount_near(t, amount, forms) for t in texts)
    return min(1.0, found / min(len(rounds), FUNDING_SCREEN_MAX_LISTED))


def _team_progress(pred: dict[str, Any], gold: dict[str, Any], task: _EvidenceTask, normalised: bool) -> float:
    """Share of gold teams (at most TEAM_MAX_LISTED) that a page a listed team cites backs as _evidence_team_tech backs
    a team: it names every word of the gold team, the technology and the company. A listed team that matched gold
    counts with all its cited URLs. Any other counts with its first cited URL only when its name reads as one taken
    from a posting: specific, not a department label the episode's job-board results showed, and not the title of the
    posting it cites. A team gold holds that the reply names wrongly still earns, so a sample that cited the right
    posting ranks above one that copied department labels."""
    yes = gold.get("yes")
    if not isinstance(yes, list):
        raise ValueError("team_tech gold needs a 'yes' list")
    if not yes or not isinstance(pred.get("teams"), list):
        return 0.0
    company = str(gold.get("company") or "")
    tech = _team_tech_patterns(str(gold.get("tech") or ""))
    company_p = task.company_patterns(company) or []
    shown = task.shown
    listed = _listed(pred, "teams")[:TEAM_MAX_LISTED]
    names = [_item_name(item) for item in listed]
    matched, _ = _team_matches(names, yes, company, normalised)
    labels = {" ".join(_norm_words(label)) for call in shown.board_calls for label in call.department_labels}
    urls: list[str] = []
    for pos, (item, name) in enumerate(zip(listed, names, strict=True)):
        cited = _item_evidence_urls(item)
        if not name or not cited:
            continue
        if pos in matched:
            urls += cited
        elif (
            _anchored(team_name_norm_tokens(_NORM_BRACKET.sub(" ", name), company))
            and " ".join(_norm_words(name)) not in labels
            and not _is_cited_title(name, cited[:1], shown)
        ):
            urls.append(cited[0])
    texts = shown.cited(urls)
    found = sum(
        any(
            _team_words_shown(form, company, t) and _backing(shown, [(k, t)], tech, [], company_p)
            for form in _entity_names(team)
            for k, t in texts
        )
        for team in yes
    )
    return min(1.0, found / min(len(yes), TEAM_MAX_LISTED))


def progress_share(
    rule: str, predicted: Any, gold: Any, evidence: EpisodeEvidence, prompt: str | None = None
) -> float:
    """How far an episode's research got toward the gold answer, in ``[0, 1]``, read from its tool results and the gold
    (never shown to the model); 0 for a reply that is not an object. funding_screen: the share of gold rounds a shown
    text names with the round's amount near the name, listed or not (:func:`_funding_progress`). team_tech and
    team_tech_norm: the share of gold teams a page the reply cites backs (:func:`_team_progress`). Raises
    ``ValueError`` for a rule outside :data:`PROGRESS_RULES` or a gold the rule cannot read."""
    if rule not in PROGRESS_RULES:
        raise ValueError(f"progress_share measures only {', '.join(PROGRESS_RULES)}, got {rule!r}")
    if isinstance(gold, str):
        gold = json.loads(gold)
    if not isinstance(gold, dict):
        raise TypeError(f"gold for {rule} must be a JSON object")
    if not isinstance(predicted, dict):
        return 0.0
    funding = rule == "funding_screen"
    shown = _Shown.build(evidence, currency_marks=funding)
    if funding:
        return _funding_progress(gold, shown)
    return _team_progress(predicted, gold, _EvidenceTask(shown, prompt), normalised=rule == "team_tech_norm")


def check_progress_credit(weights: Any) -> dict[str, float]:
    """``weights``, a mapping of rules in :data:`PROGRESS_RULES` to a weight in [0, 1], as a dict of floats. Raises
    ``ValueError`` for anything else."""
    if not isinstance(weights, Mapping):
        raise ValueError(f"progress_credit must map rules to weights, got {weights!r}")
    unknown = sorted(str(rule) for rule in weights if rule not in PROGRESS_RULES)
    if unknown:
        raise ValueError(
            f"progress_credit takes only {', '.join(PROGRESS_RULES)}, got {', '.join(map(repr, unknown))}"
        )
    out = {}
    for rule, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight <= 1:
            raise ValueError(f"progress_credit weight for {rule} must be a number in [0, 1], got {weight!r}")
        out[rule] = float(weight)
    return out


# The open_stack rules, each grading a reply's "technologies" against gold's "yes" products.
OPEN_STACK_RULES = (
    "open_stack",
    "open_stack_beyond_prior",
    "open_stack_prior_if_wrong",
    "open_stack_grounded",
    "open_stack_grounded_prior",
    "open_stack_grounded_named_prior",
)
# The rules discovery_share measures, each with the gold key that lists its items.
DISCOVERY_RULES: dict[str, str] = {
    "funding_screen": "rounds",
    "mna_screen": "targets",
    **dict.fromkeys(OPEN_STACK_RULES, "yes"),
}
# The evidence rules whose grade counts unsupported extras (listed items gold does not hold and no shown text backs).
PADDING_RULES = (*DISCOVERY_RULES, "team_tech", "team_tech_norm", "subsidiary_tech_v2")


def fetched_page_text(content: Any) -> str:
    """The text of one fetch_page result as :meth:`EpisodeEvidence.add_tool_result` keeps it: every string of a JSON
    result that has page content except its URL fields, a non-JSON result as it is, and "" for an error."""
    result = _json_or_text(content)
    if isinstance(result, dict):
        return "\n".join(_texts_without_urls(result)) if "content" in result else ""
    return result if isinstance(result, str) else ""


def _names_round(text: str, entity: Any) -> bool:
    """Whether ``text`` names a gold funding round's company with an amount within FUNDING_BACKING_RATIO of the round's
    written within AMOUNT_NEAR_COMPANY_WINDOW characters of the name, € £ and ₹ read as currency."""
    amount = to_number(entity.get("amount_usd")) if isinstance(entity, dict) else None
    if not amount:
        return False
    folded = _fold_text(_URL_IN_TEXT.sub(" ", _spell_currency_marks(text)))
    forms = _patterns(_product_forms(entity))
    return _mentions(folded, forms) and _amount_near(folded, amount, forms)


def _discovery_items(rule: str, gold: Any) -> list[Any]:
    """The gold items ``rule`` lists. Raises ``ValueError`` for a rule outside :data:`DISCOVERY_RULES` or a gold whose
    item list is missing."""
    if rule not in DISCOVERY_RULES:
        raise ValueError(f"discovery_share measures only {', '.join(DISCOVERY_RULES)}, got {rule!r}")
    if isinstance(gold, str):
        gold = json.loads(gold)
    items = gold.get(DISCOVERY_RULES[rule]) if isinstance(gold, dict) else None
    if not isinstance(items, list):
        raise ValueError(f"{rule} gold needs a {DISCOVERY_RULES[rule]!r} list")
    return items


def discovered_gold(
    rule: str, gold: Any, fetched: Iterable[tuple[str, Any]], prompt: str | None = None
) -> list[frozenset[int]] | None:
    """For each entry of ``fetched`` in order, the indices of the gold items its page names under
    :func:`discovery_share`'s rule (empty for an error or a page with no text); ``None`` where discovery_share is
    ``None``. Raises as discovery_share does."""
    items = _discovery_items(rule, gold)
    if not items:
        return None
    texts = [(str(url or ""), fetched_page_text(c)) for url, c in fetched]
    if rule == "funding_screen":
        return [frozenset(i for i, item in enumerate(items) if t and _names_round(t, item)) for _, t in texts]
    task = _EvidenceTask(_Shown({}, {}, []), prompt)
    company = task.company_patterns()
    if not company:
        return None
    forms = [_patterns(_product_forms(item)) for item in items]
    found = []
    for url, t in texts:
        page = [(shown_url_key(url), _fold_text(_URL_IN_TEXT.sub(" ", t)))] if t else []
        found.append(frozenset(i for i, f in enumerate(forms) if _backing(task.shown, page, f, [], company)))
    return found


def discovery_share(
    rule: str, gold: Any, fetched: Iterable[tuple[str, Any]], prompt: str | None = None
) -> float | None:
    """The share of the gold items that the text of at least one fetched page names, in ``[0, 1]``; ``None`` when gold
    lists none, or for mna_screen and the open_stack rules when ``prompt`` names no company. ``fetched`` holds the
    episode's fetch_page calls as (url asked for, result as the model received it); search results never count.
    funding_screen: a round counts when a page names its company with the round's amount near the name
    (:func:`_names_round`). mna_screen and the open_stack rules: a target or product counts when one page names it (by
    name, alias, domain or a form ``_ALIASES`` treats as the same) and also the company the prompt asks about (the
    acquirer, or the company whose stack it is), as :func:`_backing` backs an item, so an integration page and another
    host's documentation page never count. Raises ``ValueError`` for a rule outside :data:`DISCOVERY_RULES` or a gold
    whose item list is missing."""
    pages = discovered_gold(rule, gold, fetched, prompt)
    if pages is None:
        return None
    return len(frozenset().union(*pages)) / len(_discovery_items(rule, gold))


def check_padding_rules(rules: Iterable[str]) -> frozenset[str]:
    """``rules`` as a set. Raises ``ValueError`` for a rule outside :data:`PADDING_RULES`."""
    if isinstance(rules, str):
        raise ValueError(f"padding_penalty_rules must be a list of rules, got the string {rules!r}")
    out = frozenset(rules)
    unknown = sorted(out - set(PADDING_RULES))
    if unknown:
        raise ValueError(
            f"padding_penalty_rules takes only {', '.join(PADDING_RULES)}, got {', '.join(map(repr, unknown))}"
        )
    return out


def check_padding_penalty_by_rule(penalties: Any) -> dict[str, float]:
    """``penalties``, a mapping of rules in :data:`PADDING_RULES` to a finite per-item penalty >= 0, as a dict of
    floats. Raises ``ValueError`` for anything else."""
    if not isinstance(penalties, Mapping):
        raise ValueError(f"padding_penalty_by_rule must map rules to penalties, got {penalties!r}")
    unknown = sorted(str(rule) for rule in penalties if rule not in PADDING_RULES)
    if unknown:
        raise ValueError(
            f"padding_penalty_by_rule takes only {', '.join(PADDING_RULES)}, got {', '.join(map(repr, unknown))}"
        )
    out = {}
    for rule, penalty in penalties.items():
        if isinstance(penalty, bool) or not isinstance(penalty, (int, float)) or not 0 <= penalty < math.inf:
            raise ValueError(
                f"padding_penalty_by_rule penalty for {rule} must be a finite number >= 0, got {penalty!r}"
            )
        out[rule] = float(penalty)
    return out


def check_neutral_backed_extras(rules: Iterable[str], backing: str) -> frozenset[str]:
    """``rules`` as a set. Raises ``ValueError`` for a rule outside :data:`NEUTRAL_EXTRA_RULES` or a ``backing`` outside
    :data:`NEUTRAL_EXTRA_BACKINGS`."""
    if isinstance(rules, str):
        raise ValueError(f"neutral_backed_extras must be a list of rules, got the string {rules!r}")
    out = frozenset(rules)
    unknown = sorted(out - set(NEUTRAL_EXTRA_RULES))
    if unknown:
        raise ValueError(
            f"neutral_backed_extras takes only {', '.join(NEUTRAL_EXTRA_RULES)}, got {', '.join(map(repr, unknown))}"
        )
    if backing not in NEUTRAL_EXTRA_BACKINGS:
        raise ValueError(f"neutral_extra_backing must be one of {', '.join(NEUTRAL_EXTRA_BACKINGS)}, got {backing!r}")
    return out


def check_gold_gated_share(rules: Iterable[str]) -> frozenset[str]:
    """``rules`` as a set. Raises ``ValueError`` for a rule outside :data:`GOLD_GATED_SHARE_RULES`."""
    if isinstance(rules, str):
        raise ValueError(f"gold_gated_share must be a list of rules, got the string {rules!r}")
    out = frozenset(rules)
    unknown = sorted(out - set(GOLD_GATED_SHARE_RULES))
    if unknown:
        raise ValueError(
            f"gold_gated_share takes only {', '.join(GOLD_GATED_SHARE_RULES)}, got {', '.join(map(repr, unknown))}"
        )
    return out


def check_amount_near_company(rules: Iterable[str]) -> frozenset[str]:
    """``rules`` as a set. Raises ``ValueError`` for a rule outside :data:`AMOUNT_NEAR_COMPANY_RULES`."""
    if isinstance(rules, str):
        raise ValueError(f"amount_near_company must be a list of rules, got the string {rules!r}")
    out = frozenset(rules)
    unknown = sorted(out - set(AMOUNT_NEAR_COMPANY_RULES))
    if unknown:
        raise ValueError(
            f"amount_near_company takes only {', '.join(AMOUNT_NEAR_COMPANY_RULES)}, got {', '.join(map(repr, unknown))}"
        )
    return out


def check_count_near_shown(rules: Iterable[str]) -> frozenset[str]:
    """``rules`` as a set. Raises ``ValueError`` for a rule outside :data:`COUNT_NEAR_SHOWN_RULES`."""
    if isinstance(rules, str):
        raise ValueError(f"count_near_shown must be a list of rules, got the string {rules!r}")
    out = frozenset(rules)
    unknown = sorted(out - set(COUNT_NEAR_SHOWN_RULES))
    if unknown:
        raise ValueError(
            f"count_near_shown takes only {', '.join(COUNT_NEAR_SHOWN_RULES)}, got {', '.join(map(repr, unknown))}"
        )
    return out


def check_team_unbacked_gold_credit(credit: float) -> float:
    """``credit`` as a float. Raises ``ValueError`` outside [0, 1] or for a non-number."""
    if isinstance(credit, bool) or not isinstance(credit, (int, float)) or not 0 <= credit <= 1:
        raise ValueError(f"team_unbacked_gold_credit must be a number in [0, 1], got {credit!r}")
    return float(credit)


def grade(
    rule: str,
    predicted: Any,
    gold: Any,
    shown_urls: list[str] | None = None,
    shown_texts: dict[str, list[str]] | None = None,
    hiring_order_gate: str = "off",
    evidence_credit: str = "off",
    evidence: EpisodeEvidence | None = None,
    prompt: str | None = None,
    hiring_near_credit: float = HIRING_RANK_NEAR_CREDIT,
    neutral_backed_extras: Iterable[str] = (),
    neutral_extra_backing: str = "named",
    gold_gated_share: Iterable[str] = (),
    team_unbacked_gold_credit: float = EVIDENCE_UNSUPPORTED_CREDIT,
    amount_near_company: Iterable[str] = (),
    count_near_shown: Iterable[str] = (),
) -> GradeResult:
    """Score ``predicted`` (the parsed answer, ``None`` on a parse failure) against ``gold`` under ``rule``; the score
    is clamped to ``[0, 1]`` (``[-1, 1]`` under a ``signed`` rule) and rounded to 6 places. A malformed prediction
    scores the floor of that range, 0 or -1, with ``error`` set. ``shown_urls``, the URLs the episode fetched or got
    back from web_search and search_job_board, is read only by the rules in :data:`SHOWN_URL_RULES`, which raise
    ``ValueError`` without it. ``shown_texts``, the episode's evidence (:attr:`EpisodeEvidence.texts`), is read only
    by the rules in :data:`SHOWN_TEXT_RULES`, which raise ``ValueError`` without it. ``hiring_order_gate`` (one of
    :data:`HIRING_ORDER_GATES`) picks how the rules in :data:`HIRING_GATED_RULES` score order and leaves every other
    rule alone. ``evidence_credit`` "on" grades the rules in :data:`EVIDENCE_RULES` by what ``evidence``, the
    episode's :class:`EpisodeEvidence`, backs, reading the company and the amount floor from ``prompt`` (the comment
    above :data:`EVIDENCE_CREDIT_MODES` states the rule); those rules raise ``ValueError`` without ``evidence``, and
    hiring order is gated "near" whatever ``hiring_order_gate`` says. ``hiring_near_credit`` (0 < x <= 1) is the count
    credit both companies of a pair need for order credit wherever hiring order is gated "near".
    ``neutral_backed_extras`` (rules of :data:`NEUTRAL_EXTRA_RULES`) are the evidence rules whose backed extras cost
    nothing in precision; ``neutral_extra_backing`` (:data:`NEUTRAL_EXTRA_BACKINGS`) picks which backed extras those
    are. Unbacked extras and filter breakers keep their cost. ``gold_gated_share`` (rules of
    :data:`GOLD_GATED_SHARE_RULES`) are the evidence rules whose share term counts only when the reply matches at least
    one gold item. ``team_unbacked_gold_credit`` is the recall credit of a found gold team no shown text backs under the
    rules in :data:`TEAM_TECH_RULES`; every other rule keeps :data:`EVIDENCE_UNSUPPORTED_CREDIT`.
    ``amount_near_company`` (rules of :data:`AMOUNT_NEAR_COMPANY_RULES`) are the evidence rules whose backing amount
    must sit within :data:`AMOUNT_NEAR_COMPANY_WINDOW` characters of the company's name, with the shown pages' €, £ and
    ₹ marks read as currency. ``count_near_shown`` (rules of :data:`COUNT_NEAR_SHOWN_RULES`) are the hiring rules whose
    stated count is backed only within :data:`COUNT_NEAR_SHOWN_RATIO` of a count a job-board call for that company
    returned for its query. All five apply only under ``evidence_credit`` "on", and their defaults grade as before.
    Raises ``ValueError`` for an unknown rule or a gold
    answer the rule cannot read, and ``TypeError`` for a gold that is not a JSON object: those are dataset faults, not
    model errors."""
    if hiring_order_gate not in HIRING_ORDER_GATES:
        raise ValueError(
            f"hiring_order_gate must be one of {', '.join(HIRING_ORDER_GATES)}, got {hiring_order_gate!r}"
        )
    if evidence_credit not in EVIDENCE_CREDIT_MODES:
        raise ValueError(f"evidence_credit must be one of {', '.join(EVIDENCE_CREDIT_MODES)}, got {evidence_credit!r}")
    if not 0 < hiring_near_credit <= 1:
        raise ValueError(f"hiring_near_credit must be in (0, 1], got {hiring_near_credit!r}")
    if rule not in GRADING_RULES:
        raise ValueError(f"unknown grading rule {rule!r}; known rules: {', '.join(sorted(GRADING_RULES))}")
    neutral_rules = check_neutral_backed_extras(neutral_backed_extras, neutral_extra_backing)
    gated_rules = check_gold_gated_share(gold_gated_share)
    team_unbacked = check_team_unbacked_gold_credit(team_unbacked_gold_credit)
    near_rules = check_amount_near_company(amount_near_company)
    count_rules = check_count_near_shown(count_near_shown)
    if isinstance(gold, str):
        gold = json.loads(gold)
    if not isinstance(gold, dict):
        raise TypeError(f"gold for {rule} must be a JSON object")
    floor = -1.0 if GRADING_RULES[rule].signed else 0.0
    if not isinstance(predicted, dict):
        return GradeResult(floor, {}, "parse_failure" if predicted is None else "answer is not an object")
    if evidence_credit == "on" and rule in EVIDENCE_RULES:
        if evidence is None:
            raise ValueError(f"evidence_credit on: {rule} needs the episode's evidence (evidence)")
        result = EVIDENCE_RULES[rule](
            predicted,
            gold,
            _EvidenceTask(
                _Shown.build(evidence, currency_marks=rule in near_rules),
                prompt,
                hiring_near_credit,
                neutral_extras=rule in neutral_rules,
                neutral_extra_backing=neutral_extra_backing,
                gold_gated_share=rule in gated_rules,
                unbacked_gold_credit=team_unbacked if rule in TEAM_TECH_RULES else EVIDENCE_UNSUPPORTED_CREDIT,
                amount_near_company=rule in near_rules,
                count_near_shown=rule in count_rules,
            ),
        )
    elif rule in SHOWN_URL_RULES:
        result = _grade_open_stack_grounded(predicted, gold, shown_urls, prior=SHOWN_URL_RULES[rule])
    elif rule in SHOWN_TEXT_RULES:
        result = _grade_open_stack_grounded_named(predicted, gold, shown_texts)
    elif rule in HIRING_GATED_RULES:
        result = HIRING_GATED_RULES[rule](predicted, gold, hiring_order_gate, hiring_near_credit)
    else:
        result = GRADING_RULES[rule].grade(predicted, gold)
    result.score = round(max(floor, min(1.0, float(result.score))), 6)
    result.breakdown["has_citations"] = bool(cited_urls(predicted))
    return result
