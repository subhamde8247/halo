"""What the model reads of a research-tool result. Recordings keep gtm_bench's full result (6000-character pages, 25
jobs a page), so they stay interchangeable with harness snapshots; the view trims each result to ``ToolOutputLimits``
before the model sees it."""

from typing import Any

from halo.environments.tasks.gtm_research.tool_schemas import (
    FETCH_PAGE,
    MAX_SEARCH_RESULTS,
    SEARCH_JOB_BOARD,
    SOURCE_PAGE_CHARS,
    WEB_SEARCH,
    ToolOutputLimits,
)

ELLIPSIS = "..."


def requested_offset(args: dict[str, Any]) -> int:
    """The fetch_page offset the model asked for, read as gtm_bench reads it: a value that is no integer is 0."""
    try:
        return max(0, int(args.get("offset") or 0))
    except (TypeError, ValueError):
        return 0


def recording_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """The arguments the recorded call is made with: a fetch_page offset moves down to the start of its
    ``SOURCE_PAGE_CHARS`` chunk, the offsets gtm_bench records, so a shorter view of any offset replays."""
    if name != FETCH_PAGE:
        return args
    offset = requested_offset(args)
    return {**args, "offset": offset - offset % SOURCE_PAGE_CHARS}


def _cut(text: Any, limit: int) -> Any:
    if not isinstance(text, str) or len(text) <= limit:
        return text
    return text[: max(0, limit - len(ELLIPSIS))].rstrip() + ELLIPSIS


def _page_view(args: dict[str, Any], result: dict[str, Any], limits: ToolOutputLimits) -> dict[str, Any]:
    content = result.get("content")
    if not isinstance(content, str) or not isinstance(result.get("offset"), int):
        return result
    offset = requested_offset(args)
    start = max(0, offset - result["offset"])
    piece = content[start : start + limits.page_chars]
    end = result["offset"] + start + len(piece)
    total = result.get("total_chars")
    has_more = end < total if isinstance(total, int) else result.get("next_offset") is not None
    return {**result, "offset": offset, "content": piece, "next_offset": end if has_more and piece else None}


def _search_view(result: dict[str, Any], limits: ToolOutputLimits) -> dict[str, Any]:
    hits = result.get("results")
    if not isinstance(hits, list):
        return result
    trimmed = [
        {**hit, "snippet": _cut(hit.get("snippet"), limits.search_snippet_chars)} if isinstance(hit, dict) else hit
        for hit in hits
    ]
    return {**result, "results": trimmed}


def _job_board_view(result: dict[str, Any], limits: ToolOutputLimits) -> dict[str, Any]:
    jobs = result.get("jobs")
    if not isinstance(jobs, list):
        return result
    listed = [
        {**job, "snippet": _cut(job.get("snippet"), limits.job_snippet_chars)} if isinstance(job, dict) else job
        for job in jobs[: limits.job_board_jobs]
    ]
    view = {**result, "jobs": listed}
    if len(jobs) > len(listed):
        view["jobs_listed"] = (
            f"the first {len(listed)} of this page's {len(jobs)} jobs; matched, by_team and by_department count every "
            "matched job. Narrow with keyword or location to list others."
        )
    return view


def view_result(name: str, args: dict[str, Any], result: dict[str, Any], limits: ToolOutputLimits) -> dict[str, Any]:
    """``result`` cut to what the model reads; an error result passes unchanged."""
    if "error" in result:
        return result
    if name == FETCH_PAGE:
        return _page_view(args, result, limits)
    if name == WEB_SEARCH:
        return _search_view(result, limits)
    if name == SEARCH_JOB_BOARD:
        return _job_board_view(result, limits)
    return result


def cut_job_snippets(result: dict[str, Any], limits: ToolOutputLimits) -> dict[str, Any]:
    """A v2 search_job_board result with each listed job's snippet cut to ``limits``; v2's own page_size decides how
    many jobs are listed."""
    jobs = result.get("jobs")
    if not isinstance(jobs, list):
        return result
    cut = [
        {**job, "snippet": _cut(job.get("snippet"), limits.job_snippet_chars)} if isinstance(job, dict) else job
        for job in jobs
    ]
    return {**result, "jobs": cut}


def max_results_note(args: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """v2's web_search result: a max_results over the cap is clamped as before, and now says so."""
    try:
        asked = int(args.get("max_results") or 0)
    except (TypeError, ValueError):
        return result
    if asked <= MAX_SEARCH_RESULTS or "error" in result:
        return result
    return {
        **result,
        "note": f"max_results {asked} is over the cap of {MAX_SEARCH_RESULTS}, so at most {MAX_SEARCH_RESULTS} "
        "results were returned",
    }
