"""The scheduled gate and the executive summary.

The gate output must be **deterministic and coarse**. The corpus grows every
day, so exact counts and decimals would read as "changed" on every tick and a
monitor watching this output would wake the agent every single day. Integers
move only when something real moves.
"""

from __future__ import annotations

import collections
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TypedDict

from ._wire import parse_json_object
from .aggregate import human_bytes, human_tokens, pct, totals
from .classify import coarse
from .corpus import TOOLS, pretty_corpus
from .transcript import SessionKind, SessionReport


class RuleId(Enum):
    """Identifiers for every health gate threshold rule."""

    AVOIDABLE_PCT_DELTA = "avoidable_pct_delta"
    AVOIDABLE_PCT_ABS = "avoidable_pct_abs"
    REREAD_PCT = "reread_pct"
    TOP_CATEGORY_PCT = "top_category_pct"
    NEW_SIGNATURE_CALLS = "new_signature_calls"
    VERSION_DRIFT = "version_drift"


@dataclass(frozen=True, slots=True)
class HealthRules:
    avoidable_pct_delta: float = 1.0  # points worse than the last run
    avoidable_pct_abs: float = 12.0  # or this bad outright
    reread_pct: float = 60.0  # share of read calls that are re-reads
    top_category_pct: float = 30.0  # one subsystem owning this much exposure
    new_signature_calls: int = 20  # a new repeated invocation this hot


RULES = HealthRules()


@dataclass(frozen=True, slots=True)
class ToolVersion:
    installed: str | None
    repo: str | None

    @property
    def is_stale(self) -> bool:
        return bool(self.installed) and self.installed != self.repo


class HealthStateWire(TypedDict):
    avoidable_pct: float
    top_category: str
    known_signatures: list[str]


@dataclass(frozen=True, slots=True)
class HealthState:
    """Persisted baseline from the previous health run."""

    avoidable_pct: float | None = None
    top_category: str = "-"
    known_signatures: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class Finding:
    rule: RuleId
    detail: str


@dataclass(frozen=True, slots=True)
class Gate:
    findings: tuple[Finding, ...] = ()
    avoidable_pct: float = 0.0
    top_category: str = "-"
    top_category_pct: float = 0.0
    reread_pct: float | None = None
    stale_installs: tuple[str, ...] = ()
    known_signatures: tuple[str, ...] = ()

    @property
    def is_alert(self) -> bool:
        return bool(self.findings)


def exposure_by_owner(rows: list[SessionReport]) -> collections.Counter[str]:
    out: collections.Counter[str] = collections.Counter()
    for row in rows:
        for key, value in row.exposure_by_cat.items():
            out[coarse(key)] += value
    return out


def signatures(rows: list[SessionReport]) -> collections.Counter[str]:
    out: collections.Counter[str] = collections.Counter()
    for row in rows:
        for sig, stats in row.signatures.items():
            out[sig] += stats.calls
    return out


def installed_versions() -> dict[str, ToolVersion]:
    """Effective installed version vs in-repo version for each tool.

    "Installed" means the binary first on PATH, not a version found in some
    site-packages directory. Two install roots can disagree, and asking the
    binary is the only answer that matches what a session will run.
    """
    out: dict[str, ToolVersion] = {}
    for name, repo in TOOLS:
        executable = shutil.which(name)
        installed: str | None = None
        if executable:
            try:
                done = subprocess.run(
                    [executable, "--version"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=20,
                )
                match = re.search(r"(\d+\.\d+\.\d+)", done.stdout or done.stderr or "")
                installed = match.group(1) if match else None
            except (OSError, subprocess.SubprocessError):
                installed = None
        cargo = Path(repo).expanduser() / "Cargo.toml"
        repo_version: str | None = None
        if cargo.is_file():
            for line in cargo.read_text(errors="replace").splitlines():
                match = re.match(r'\s*version\s*=\s*"([^"]+)"', line)
                if match:
                    repo_version = match.group(1)
                    break
        out[name] = ToolVersion(installed=installed, repo=repo_version)
    return out


def _threshold_findings(
    avoidable_pct: float,
    top_category: str,
    top_category_pct: float,
    reread_pct: float | None,
    previous: HealthState,
) -> list[Finding]:
    findings: list[Finding] = []
    # a rise can only be judged against a baseline; on the first run there is
    # nothing to rise from, and treating that as +7.6 points would alert on
    # every fresh state file
    if previous.avoidable_pct is not None:
        rose = avoidable_pct - previous.avoidable_pct
        if rose > RULES.avoidable_pct_delta:
            findings.append(
                Finding(
                    RuleId.AVOIDABLE_PCT_DELTA,
                    f"uninformative requests rose {previous.avoidable_pct:.1f}% -> "
                    f"{avoidable_pct:.1f}% (limit +{RULES.avoidable_pct_delta})",
                )
            )
    if avoidable_pct > RULES.avoidable_pct_abs:
        findings.append(
            Finding(
                RuleId.AVOIDABLE_PCT_ABS,
                f"{avoidable_pct:.1f}% of requests are uninformative "
                f"(threshold {RULES.avoidable_pct_abs}%)",
            )
        )
    if top_category_pct > RULES.top_category_pct:
        findings.append(
            Finding(
                RuleId.TOP_CATEGORY_PCT,
                f"{top_category} owns {top_category_pct:.1f}% of all exposure",
            )
        )
    if reread_pct is not None and reread_pct > RULES.reread_pct:
        findings.append(
            Finding(
                RuleId.REREAD_PCT,
                f"{reread_pct:.1f}% of read calls re-read a file (threshold {RULES.reread_pct}%)",
            )
        )
    return findings


def evaluate(
    rows: list[SessionReport],
    all_rows: list[SessionReport],
    previous: HealthState | None = None,
    reread_pct: float | None = None,
    check_versions: bool = True,
) -> Gate:
    """Apply every threshold. ``rows`` is the scope being judged."""
    baseline = previous if previous is not None else HealthState()
    total = totals(rows)
    avoidable_pct = pct(total.avoidable_requests, total.requests)

    owners = exposure_by_owner(rows)
    top_category = "-"
    top_category_pct = 0.0
    if owners:
        top_category, top_value = owners.most_common(1)[0]
        top_category_pct = pct(top_value, sum(owners.values()))

    findings = _threshold_findings(
        avoidable_pct, top_category, top_category_pct, reread_pct, baseline
    )

    sig = signatures([r for r in all_rows if r.kind is SessionKind.MAIN])
    # The first run has no baseline at all. A baseline that happens to be empty
    # still counts as a baseline, so check for None rather than emptiness.
    if baseline.known_signatures is not None:
        known = set(baseline.known_signatures)
        hot_new = [
            (s, c)
            for s, c in sig.most_common(300)
            if s not in known and c >= RULES.new_signature_calls
        ]
        if hot_new:
            sig_text, count = hot_new[0]
            findings.append(
                Finding(
                    RuleId.NEW_SIGNATURE_CALLS,
                    f"{count} calls of a new invocation: {' '.join(sig_text.split())[:120]}",
                )
            )
    known_signatures = tuple(s for s, _ in sig.most_common(3000))

    stale_installs: list[str] = []
    if check_versions:
        drift = installed_versions()
        stale_installs = [name for name, version in drift.items() if version.is_stale]
        if stale_installs:
            detail = ", ".join(
                f"{name} {drift[name].installed} -> {drift[name].repo}" for name in stale_installs
            )
            findings.append(Finding(RuleId.VERSION_DRIFT, "stale installs: " + detail))

    return Gate(
        findings=tuple(findings),
        avoidable_pct=avoidable_pct,
        top_category=top_category,
        top_category_pct=top_category_pct,
        reread_pct=reread_pct,
        stale_installs=tuple(stale_installs),
        known_signatures=known_signatures,
    )


def render_verdict(gate: Gate) -> str:
    """The deterministic block a cron ``monitor`` gate diffs."""
    lines = [
        f"verdict: {'ALERT' if gate.is_alert else 'OK'}",
        f"avoidable_pct: {round(gate.avoidable_pct)}",
        f"top_category: {gate.top_category} {round(gate.top_category_pct)}",
        f"reread_pct: {'na' if gate.reread_pct is None else round(gate.reread_pct)}",
        "stale_installs: "
        + (",".join(sorted(gate.stale_installs)) if gate.stale_installs else "none"),
    ]
    lines += [f"rule: {f.rule.value} | {f.detail}" for f in gate.findings]
    return "\n".join(lines)


def load_state(path: Path) -> HealthState:
    try:
        raw_text = path.read_text()
    except OSError:
        return HealthState()
    wire = parse_json_object(raw_text)
    if wire is None:
        return HealthState()
    avoidable_pct = wire.number("avoidable_pct") if wire.has("avoidable_pct") else None
    top_category = wire.text("top_category", "-")
    known_signatures = wire.str_list("known_signatures") if wire.has("known_signatures") else None
    return HealthState(
        avoidable_pct=avoidable_pct,
        top_category=top_category,
        known_signatures=known_signatures,
    )


def save_state(path: Path, gate: Gate) -> None:
    path.resolve().parent.mkdir(parents=True, exist_ok=True)
    payload: HealthStateWire = {
        "avoidable_pct": gate.avoidable_pct,
        "top_category": gate.top_category,
        "known_signatures": list(gate.known_signatures),
    }
    with path.open("w") as handle:
        json.dump(payload, handle)


def _largest_result(all_rows: list[SessionReport]) -> tuple[int, str, str] | None:
    """The single biggest tool result on the machine, if any."""
    biggest: list[tuple[int, str, str]] = [
        (entry.bytes, entry.cat, pretty_corpus(row.corpus))
        for row in all_rows
        for entry in row.top_biggest
    ]
    return max(biggest) if biggest else None


def _worst_session_block(all_rows: list[SessionReport], count: int = 6) -> list[str]:
    worst = sorted(all_rows, key=lambda r: -r.exposure_bytes)[:count]
    if not worst:
        return []
    lines = [
        "",
        "## Worst sessions by exposure",
        "",
        "| exposure | requests | calls | repo |",
        "|---|---|---|---|",
    ]
    for row in worst:
        lines.append(
            f"| {human_bytes(row.exposure_bytes)} | {row.responses:,} | "
            f"{row.tool_calls:,} | {pretty_corpus(row.corpus)} |"
        )
    return lines


def exec_summary(
    rows: list[SessionReport],
    gate: Gate,
    all_rows: list[SessionReport] | None = None,
    per_repo_top: int = 18,
) -> str:
    """The executive summary, as markdown."""
    all_rows = all_rows if all_rows is not None else rows
    total = totals(all_rows)
    lines: list[str] = [
        "# Context health - executive summary",
        "",
        f"**Scope:** {total.sessions:,} transcripts, {total.requests:,} model requests, "
        f"{total.tool_calls:,} tool calls.",
        "",
        f"**{human_tokens(total.input_tokens)} input tokens billed "
        f"({human_tokens(total.output_tokens)} output).** "
        f"{human_bytes(total.result_bytes)} of tool output became "
        f"**{human_bytes(total.exposure)} of re-sent context** "
        f"({total.exposure / max(total.result_bytes, 1):.0f}x).",
        "",
        f"**{total.avoidable_requests:,} requests "
        f"({pct(total.avoidable_requests, total.requests):.1f}%) carried no new "
        f"information** - {human_tokens(total.avoidable_tokens)} input tokens "
        f"({pct(total.avoidable_tokens, total.input_tokens):.1f}% of the bill).",
        "",
        "## Action needed",
    ]
    if gate.findings:
        lines += [f"- **{f.rule.value}** - {f.detail}" for f in gate.findings]
    else:
        lines.append("- Nothing tripped a threshold this run.")

    lines += [
        "",
        "## Per repository",
        "",
        "| repo | sessions | requests | exposure | avoidable | worst subsystem |",
        "|---|---|---|---|---|---|",
    ]
    grouped: dict[str, list[SessionReport]] = {}
    for row in rows:
        grouped.setdefault(row.corpus, []).append(row)
    ordered = sorted(grouped.items(), key=lambda kv: -sum(r.exposure_bytes for r in kv[1]))
    for corpus, group in ordered[:per_repo_top]:
        group_totals = totals(group)
        owners = exposure_by_owner(group)
        if owners:
            top_owner, top_value = owners.most_common(1)[0]
            worst = f"{top_owner} {pct(top_value, sum(owners.values())):.0f}%"
        else:
            worst = "-"
        lines.append(
            f"| {pretty_corpus(corpus)} | {group_totals.sessions:,} | "
            f"{group_totals.requests:,} | {human_bytes(group_totals.exposure)} | "
            f"{pct(group_totals.avoidable_requests, group_totals.requests):.1f}% | {worst} |"
        )

    lines += ["", "## Machine-wide partition", "", "| subsystem | share of exposure |", "|---|---|"]
    owners_all = exposure_by_owner(all_rows)
    owner_total = sum(owners_all.values())
    for owner, value in owners_all.most_common(10):
        lines.append(f"| {owner} | {pct(value, owner_total):.1f}% |")

    if gate.reread_pct is not None:
        lines += [
            "",
            f"**Re-reading:** {gate.reread_pct:.1f}% of read-ish calls re-read a file "
            "already read in the same session.",
        ]

    largest = _largest_result(all_rows)
    if largest is not None:
        size, category, corpus = largest
        lines += [
            "",
            f"**No single-result blowup:** the largest one result is {human_bytes(size)} "
            f"({category}, {corpus}). The cost is count x persistence, not one giant output.",
        ]

    lines += _worst_session_block(all_rows)

    drift = installed_versions()
    lines += [
        "",
        "## Tool version drift",
        "",
        "| tool | installed (on PATH) | in repo | |",
        "|---|---|---|---|",
    ]
    for name in sorted(drift):
        version = drift[name]
        state = "**stale**" if version.installed != version.repo else "current"
        lines.append(f"| {name} | {version.installed} | {version.repo} | {state} |")

    lines += [
        "",
        "## What to do about it",
        "",
        "1. Route every wait through the fail-fast watcher; forbid bare `sleep` "
        "before a `gh` poll.",
        "2. Stop reading source through bash - repo map first, then a session read "
        "ledger that answers a re-read with `<path> unchanged since request N`.",
        "3. Extend the `gh` read broker to porcelain (`gh issue list`, `gh pr view`, "
        "`gh run view`).",
        "4. Count poll streaks on normalised output, not exact argv, and return "
        "`still <status>, unchanged for N polls`.",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "Finding",
    "Gate",
    "HealthRules",
    "HealthState",
    "HealthStateWire",
    "RULES",
    "RuleId",
    "ToolVersion",
    "evaluate",
    "exec_summary",
    "exposure_by_owner",
    "installed_versions",
    "load_state",
    "render_verdict",
    "save_state",
    "signatures",
]
