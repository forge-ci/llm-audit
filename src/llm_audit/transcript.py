"""Read Claude-harness transcripts and compute the per-session cost metrics.

A transcript row is one of ``assistant`` / ``user`` / ``system`` / ... The two
that matter here are an assistant row carrying ``tool_use`` blocks and a user
row carrying the matching ``tool_result`` blocks. ``usage`` lives on the
assistant row.

The core metric is **exposure**::

    exposure(result) = result_bytes x (requests that come after it)

A tool result is not paid for once. It stays in the conversation until
compaction, so every later request re-sends it as cached input. Raw byte totals
rank the wrong things: a 20 KB result early in a long session is billed
hundreds of times, a 60 KB result at the end once.

The secondary metric is an **avoidable request**: one whose every tool result
carried no new information. It re-sent the whole conversation to learn nothing,
and its own ``usage`` row measures the bill.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import TypeAlias, TypedDict

from ._wire import JsonValue, WireMap, parse_json_object
from .classify import classify_command, coarse, filekey, normalize_output
from .window import in_window

# An empty result carries no information at all -- it is what every `sleep 60`
# in a poll loop produces -- so it gets a sentinel digest instead of being
# skipped, or it would escape the count entirely.
EMPTY_DIGEST = "<EMPTY>"

_WS = re.compile(r"\s+")
_TMP = re.compile(r"/tmp/[A-Za-z0-9_.-]+")
_SHA = re.compile(r"\b[0-9a-f]{7,40}\b")


class SessionKind(Enum):
    """Where a transcript sits in the Claude-harness state directory."""

    MAIN = "main"
    SUBAGENT = "subagent"
    NESTED = "nested"

    @classmethod
    def parse(cls, raw: str) -> SessionKind:
        for member in cls:
            if member.value == raw:
                return member
        return cls.MAIN


class RecordType(Enum):
    """Top-level ``type`` of one transcript JSONL row."""

    SYSTEM = "system"
    ASSISTANT = "assistant"
    USER = "user"
    OTHER = "other"

    @classmethod
    def parse(cls, raw: str) -> RecordType:
        for member in cls:
            if member is not cls.OTHER and member.value == raw:
                return member
        return cls.OTHER


class BlockType(Enum):
    """Content block ``type`` inside a transcript message."""

    TOOL_USE = "tool_use"
    TOOL_RESULT = "tool_result"
    IMAGE = "image"
    TEXT = "text"
    OTHER = "other"

    @classmethod
    def parse(cls, raw: str) -> BlockType:
        for member in cls:
            if member is not cls.OTHER and member.value == raw:
                return member
        return cls.OTHER


@dataclass(frozen=True, slots=True)
class ToolInput:
    """Typed subset of ``tool_use.input`` fields inspected by llm-audit."""

    command: str = ""
    file_path: str = ""
    path: str = ""
    pattern: str = ""
    url: str = ""
    query: str = ""
    description: str = ""
    prompt: str = ""

    def signature_parts(self) -> tuple[str, ...]:
        values = (
            self.file_path,
            self.path,
            self.pattern,
            self.url,
            self.query,
            self.description,
            self.prompt,
        )
        return tuple(v[:200] for v in values if v)


@dataclass(frozen=True, slots=True)
class Call:
    """One ``tool_use`` block, classified."""

    tool: str
    category: str
    signature: str
    # command and file_path are captured verbatim from the tool's JSON input, so
    # they stay str: they are shell/command text, not filesystem paths we own.
    command: str
    file_path: str
    tool_input: ToolInput


@dataclass(frozen=True, slots=True)
class Result:
    """One ``tool_result`` block, with the call it answered."""

    call: Call
    size: int
    text: str
    responses_before: int
    # Vision tokens this result cost, and the base64 payload it was delivered
    # as, when it is an image. Zero for text.
    image_tokens: int = 0
    image_payload: int = 0


class UsageWire(TypedDict):
    input: int
    cache_read: int
    cache_write: int
    output: int
    peak_context: int


@dataclass(frozen=True, slots=True)
class Usage:
    input: int = 0
    cache_read: int = 0
    cache_write: int = 0
    output: int = 0
    peak_context: int = 0

    @property
    def billed(self) -> int:
        """Input tokens this request actually paid for."""
        return self.input + self.cache_read + self.cache_write

    def to_wire(self) -> UsageWire:
        return {
            "input": self.input,
            "cache_read": self.cache_read,
            "cache_write": self.cache_write,
            "output": self.output,
            "peak_context": self.peak_context,
        }


@dataclass(frozen=True, slots=True)
class ImageSource:
    """Base64 image payload from a content block."""

    data: str = ""


@dataclass(frozen=True, slots=True)
class TextPart:
    text: str


@dataclass(frozen=True, slots=True)
class ImagePart:
    source: ImageSource


@dataclass(frozen=True, slots=True)
class RawJsonPart:
    byte_length: int


ResultPart: TypeAlias = TextPart | ImagePart | RawJsonPart


@dataclass(frozen=True, slots=True)
class ToolUseBlock:
    id: str
    name: str
    tool_input: ToolInput


@dataclass(frozen=True, slots=True)
class ToolResultBlock:
    tool_use_id: str = ""
    parts: tuple[ResultPart, ...] = ()
    text_value: str = ""


@dataclass(frozen=True, slots=True)
class TranscriptMessage:
    id: str = ""
    usage: Usage | None = None
    tool_uses: tuple[ToolUseBlock, ...] = ()
    tool_results: tuple[ToolResultBlock, ...] = ()


@dataclass(frozen=True, slots=True)
class TranscriptRecord:
    record_type: RecordType
    uuid: str = ""
    subtype: str = ""
    timestamp: str | None = None
    cwd: str = ""
    is_sidechain: bool = False
    message: TranscriptMessage | None = None


def normalize_signature(tool: str, tool_input: ToolInput) -> str:
    """A stable fingerprint of a call, for duplicate and sequence detection."""
    if tool == "Bash":
        cmd = _WS.sub(" ", tool_input.command).strip()
        cmd = _TMP.sub("/tmp/<f>", cmd)
        cmd = _SHA.sub("<sha>", cmd)
        return "Bash::" + cmd[:400]
    return f"{tool}::{'|'.join(tool_input.signature_parts())}"


def category_for(tool: str, tool_input: ToolInput) -> str:
    """The subsystem that owns a call: shell commands by their binary."""
    if tool == "Bash":
        return classify_command(tool_input.command)
    if tool in ("BashOutput", "KillShell"):
        return "bash:control"
    return _TOOL_CATEGORY.get(tool, "tool:" + tool)


_TOOL_CATEGORY: dict[str, str] = {
    "Read": "file:read",
    "Write": "file:write",
    "Edit": "file:edit",
    "NotebookEdit": "file:edit",
    "MultiEdit": "file:edit",
    "Grep": "search:grep",
    "Glob": "search:glob",
    "Task": "subagent",
    "Agent": "subagent",
    "SendMessage": "subagent",
    "WebFetch": "web",
    "WebSearch": "web",
    "TodoWrite": "planning",
    "ExitPlanMode": "planning",
    "ToolSearch": "harness",
    "Skill": "harness",
    "Monitor": "harness",
    "TaskStop": "harness",
    "ListAgents": "harness",
    "Workflow": "harness",
    "ScheduleWakeup": "harness",
    "SendFeedback": "harness",
    "AskUserQuestion": "user",
}


def _parse_tool_input(raw: WireMap | None) -> ToolInput:
    if raw is None:
        return ToolInput()
    return ToolInput(
        command=raw.coerce_text("command"),
        file_path=raw.text("file_path"),
        path=raw.text("path"),
        pattern=raw.text("pattern"),
        url=raw.text("url"),
        query=raw.text("query"),
        description=raw.text("description"),
        prompt=raw.text("prompt"),
    )


def _parse_result_list_part(item: JsonValue) -> tuple[ResultPart | None, str]:
    if isinstance(item, str):
        return TextPart(item), item
    if not isinstance(item, Mapping):
        return None, ""
    wire = WireMap(item)
    if BlockType.parse(wire.text("type")) is BlockType.IMAGE:
        source = wire.child("source") or wire
        return ImagePart(ImageSource(data=source.text("data"))), ""
    text = wire.optional_text("text")
    if text is not None:
        return TextPart(text), text
    return RawJsonPart(len(json.dumps(item))), ""


def _parse_result_parts(raw: WireMap) -> tuple[tuple[ResultPart, ...], str]:
    content = raw.raw("content")
    text_source = content
    if content is None:
        content = raw.raw("text")
    if content is None:
        return (), ""
    if isinstance(content, str):
        return (TextPart(content),), content if isinstance(text_source, str) else ""
    if not isinstance(content, list):
        return (RawJsonPart(len(json.dumps(content))),), ""
    parts: list[ResultPart] = []
    text_bits: list[str] = []
    for item in content:
        part, text_piece = _parse_result_list_part(item)
        if part is not None:
            parts.append(part)
        if text_piece:
            text_bits.append(text_piece)
    text_value = "".join(text_bits) if isinstance(text_source, list) else ""
    return tuple(parts), text_value


def _parse_message(raw: WireMap | None) -> TranscriptMessage | None:
    if raw is None:
        return None
    usage_wire = raw.child("usage")
    usage = _usage_from_wire(usage_wire) if usage_wire is not None else None
    tool_uses: list[ToolUseBlock] = []
    tool_results: list[ToolResultBlock] = []
    for block in raw.child_list("content"):
        btype = BlockType.parse(block.text("type"))
        if btype is BlockType.TOOL_USE:
            block_id = block.optional_text("id")
            if block_id is not None:
                tool_uses.append(
                    ToolUseBlock(
                        id=block_id,
                        name=block.coerce_text("name", "?"),
                        tool_input=_parse_tool_input(block.child("input")),
                    )
                )
        elif btype is BlockType.TOOL_RESULT:
            parts, text_value = _parse_result_parts(block)
            tool_results.append(
                ToolResultBlock(
                    tool_use_id=block.text("tool_use_id"),
                    parts=parts,
                    text_value=text_value,
                )
            )
    return TranscriptMessage(
        id=raw.text("id"),
        usage=usage,
        tool_uses=tuple(tool_uses),
        tool_results=tuple(tool_results),
    )


def _parse_record(raw: WireMap) -> TranscriptRecord:
    return TranscriptRecord(
        record_type=RecordType.parse(raw.text("type")),
        uuid=raw.text("uuid"),
        subtype=raw.coerce_text("subtype"),
        timestamp=raw.optional_text("timestamp"),
        cwd=raw.coerce_text("cwd"),
        is_sidechain=raw.flag("isSidechain"),
        message=_parse_message(raw.child("message")),
    )


def iter_records(path: Path) -> Iterator[TranscriptRecord]:
    """Stream one transcript's records, skipping blank and unparseable lines."""
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            wire = parse_json_object(line)
            if wire is not None:
                yield _parse_record(wire)


# A vision image is billed by its pixels, not by the length of its base64
# payload. A 320 kB screenshot is ~1,000 tokens -- about 4 kB of context --
# while 320 kB of text is ~80,000 tokens. Counting the payload made screenshots
# look like 57 % of all exposure on 2026-11-01 when they were under 2 % of the
# tokens, so the audit steered every optimisation at the wrong subsystem.
BYTES_PER_TOKEN = 4
# Tokens for an image whose header we cannot parse: a full desktop screenshot.
DEFAULT_IMAGE_TOKENS = 2_000
# Longest base64 prefix decoded to find image dimensions.
_IMAGE_HEADER_CHARS = 8_000


def _png_size(raw: bytes) -> tuple[int, int] | None:
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    width = int.from_bytes(raw[16:20], "big")
    height = int.from_bytes(raw[20:24], "big")
    return (width, height) if width and height else None


def _gif_size(raw: bytes) -> tuple[int, int] | None:
    if len(raw) < 10 or raw[:3] != b"GIF":
        return None
    width = int.from_bytes(raw[6:8], "little")
    height = int.from_bytes(raw[8:10], "little")
    return (width, height) if width and height else None


def _jpeg_size(raw: bytes) -> tuple[int, int] | None:
    if len(raw) < 4 or raw[:2] != b"\xff\xd8":
        return None
    offset = 2
    while offset + 9 < len(raw):
        if raw[offset] != 0xFF:
            offset += 1
            continue
        marker = raw[offset + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            offset += 2
            continue
        segment = int.from_bytes(raw[offset + 2 : offset + 4], "big")
        if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB}:
            height = int.from_bytes(raw[offset + 5 : offset + 7], "big")
            width = int.from_bytes(raw[offset + 7 : offset + 9], "big")
            return (width, height) if width and height else None
        if segment < 2:
            return None
        offset += 2 + segment
    return None


def _image_size(raw: bytes) -> tuple[int, int] | None:
    return _png_size(raw) or _gif_size(raw) or _jpeg_size(raw)


def image_tokens(source: ImageSource) -> int:
    """Vision tokens one image block costs, from its pixel dimensions.

    Anthropic bills an image at ``width * height / 750`` tokens (a 390x1600
    phone screenshot is 832). An unparseable header falls back to a full
    screenshot rather than to the base64 length, which would put us back where
    we started.
    """
    data = source.data
    if not data:
        return DEFAULT_IMAGE_TOKENS
    try:
        raw = base64.b64decode(data[:_IMAGE_HEADER_CHARS])
    except (ValueError, TypeError):
        return DEFAULT_IMAGE_TOKENS
    size = _image_size(raw) if raw else None
    if size is None:
        return DEFAULT_IMAGE_TOKENS
    width, height = size
    return max(1, (width * height) // 750)


def result_detail(block: ToolResultBlock) -> tuple[int, int, int]:
    """``(context_bytes, image_tokens, image_payload_bytes)`` for one result.

    ``context_bytes`` is what the result really costs to keep in the window:
    text bytes as written, image payloads at their vision-token equivalent.
    """
    total = 0
    tokens = 0
    payload = 0
    for part in block.parts:
        if isinstance(part, TextPart):
            total += len(part.text)
        elif isinstance(part, ImagePart):
            cost = image_tokens(part.source)
            tokens += cost
            payload += len(part.source.data)
            total += cost * BYTES_PER_TOKEN
        else:
            total += part.byte_length
    return (total, tokens, payload)


def result_bytes(block: ToolResultBlock) -> int:
    """Context bytes one tool result contributes, images at vision cost."""
    return result_detail(block)[0]


def result_text(block: ToolResultBlock) -> str:
    return block.text_value


@dataclass(slots=True)
class SessionRead:
    """Everything one transcript pass produces."""

    results: list[Result] = field(default_factory=list)
    responses: int = 0
    usage: list[Usage] = field(default_factory=list)
    cwd: str = ""
    compactions: int = 0
    sidechain_results: int = 0
    sidechain_bytes: int = 0


def _make_call(block: ToolUseBlock) -> Call:
    tool = block.name
    tool_input = block.tool_input
    return Call(
        tool=tool,
        category=category_for(tool, tool_input),
        signature=normalize_signature(tool, tool_input),
        command=tool_input.command,
        file_path=tool_input.file_path or tool_input.path,
        tool_input=tool_input,
    )


def _take_assistant(
    record: TranscriptRecord,
    message: TranscriptMessage,
    out: SessionRead,
    pending: dict[str, Call],
    seen_ids: set[str],
) -> None:
    """Count one model request and register the calls it asked for."""
    msg_id = message.id or record.uuid
    if msg_id and msg_id not in seen_ids:
        seen_ids.add(msg_id)
        out.responses += 1
        if message.usage is not None:
            out.usage.append(message.usage)
    for use in message.tool_uses:
        pending[use.id] = _make_call(use)


def _take_results(
    results: tuple[ToolResultBlock, ...],
    out: SessionRead,
    pending: dict[str, Call],
    is_side: bool,
    drop_unmatched: bool = False,
) -> None:
    """Record the results a request received, attributing each to its call.

    ``drop_unmatched`` is set when a time window is active: a result whose
    ``tool_use`` fell outside the window has no call to attach to, and
    inventing an "unknown" bucket for it would report out-of-window work as
    in-window.
    """
    for block in results:
        size, img_tokens, img_payload = result_detail(block)
        if is_side:
            out.sidechain_results += 1
            out.sidechain_bytes += size
            continue
        call = pending.pop(block.tool_use_id, None) if block.tool_use_id else None
        if call is None:
            if drop_unmatched:
                continue
            call = Call("?", "unknown", "?", "", "", ToolInput())
        out.results.append(
            Result(
                call=call,
                size=size,
                text=result_text(block),
                responses_before=out.responses,
                image_tokens=img_tokens,
                image_payload=img_payload,
            )
        )


def read_session(
    path: Path,
    kind: SessionKind = SessionKind.MAIN,
    since: datetime | None = None,
) -> SessionRead:
    """One pass over a transcript.

    ``kind`` controls sidechain handling. A main session's file can embed
    sidechain records that belong to a subagent, but a subagent's own file is
    sidechain from top to bottom: skipping there would zero it, and subagent
    context is billed like any other.

    ``since`` scopes the pass to a time window. Only records at or after the
    cutoff are read, so ``responses``, ``usage`` and every exposure figure come
    out as "what this window cost" rather than "what the session cost". A
    session that began three days ago therefore contributes only its in-window
    requests and results.
    """
    skip_sidechain = kind is SessionKind.MAIN
    out = SessionRead()
    pending: dict[str, Call] = {}
    seen_ids: set[str] = set()

    for record in iter_records(path):
        if not in_window(record.timestamp, since):
            continue
        if record.record_type is RecordType.SYSTEM:
            if "compact" in record.subtype:
                out.compactions += 1
            continue
        if record.record_type not in (RecordType.ASSISTANT, RecordType.USER):
            continue
        if not out.cwd and record.cwd:
            out.cwd = record.cwd
        message = record.message
        if message is None or (not message.tool_uses and not message.tool_results):
            continue
        if record.record_type is RecordType.ASSISTANT:
            _take_assistant(record, message, out, pending, seen_ids)
        else:
            is_side = record.is_sidechain and skip_sidechain
            _take_results(
                message.tool_results,
                out,
                pending,
                is_side,
                drop_unmatched=since is not None,
            )
    return out


def _usage_from_wire(raw: WireMap) -> Usage:
    cache_read = raw.integer("cache_read_input_tokens")
    cache_write = raw.integer("cache_creation_input_tokens")
    tokens_in = raw.integer("input_tokens")
    return Usage(
        input=tokens_in,
        cache_read=cache_read,
        cache_write=cache_write,
        output=raw.integer("output_tokens"),
        peak_context=cache_read + cache_write + tokens_in,
    )


def _digest(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=8).hexdigest()


class ShareEntryWire(TypedDict):
    v: int
    pct: float


@dataclass(frozen=True, slots=True)
class ShareEntry:
    v: int
    pct: float

    def to_wire(self) -> ShareEntryWire:
        return {"v": self.v, "pct": self.pct}


@dataclass(frozen=True, slots=True)
class OrderRun:
    category: str
    count: int

    def to_wire(self) -> list[str | int]:
        return [self.category, self.count]


class TopDupWire(TypedDict):
    sig: str
    cat: str
    calls: int
    bytes: int
    exposure: int
    redundant_exposure: int


@dataclass(frozen=True, slots=True)
class TopDupEntry:
    sig: str
    cat: str
    calls: int
    bytes: int
    exposure: int
    redundant_exposure: int

    def to_wire(self) -> TopDupWire:
        return {
            "sig": self.sig,
            "cat": self.cat,
            "calls": self.calls,
            "bytes": self.bytes,
            "exposure": self.exposure,
            "redundant_exposure": self.redundant_exposure,
        }


class TopBiggestWire(TypedDict):
    bytes: int
    cat: str
    tool: str
    sig: str
    later: int


@dataclass(frozen=True, slots=True)
class TopBiggestEntry:
    bytes: int
    cat: str
    tool: str
    sig: str
    later: int

    def to_wire(self) -> TopBiggestWire:
        return {
            "bytes": self.bytes,
            "cat": self.cat,
            "tool": self.tool,
            "sig": self.sig,
            "later": self.later,
        }


class TopReplayedWire(TypedDict):
    bytes: int
    calls: int


@dataclass(frozen=True, slots=True)
class TopReplayedEntry:
    bytes: int
    calls: int

    def to_wire(self) -> TopReplayedWire:
        return {"bytes": self.bytes, "calls": self.calls}


class NormRepeatExampleWire(TypedDict):
    cat: str
    exposure: int


@dataclass(frozen=True, slots=True)
class NormRepeatExample:
    cat: str
    exposure: int

    def to_wire(self) -> NormRepeatExampleWire:
        return {"cat": self.cat, "exposure": self.exposure}


class SignatureStatsWire(TypedDict):
    calls: int
    bytes: int
    exposure: int
    cat: str


@dataclass(frozen=True, slots=True)
class SignatureStats:
    calls: int
    bytes: int
    exposure: int
    cat: str

    def to_wire(self) -> SignatureStatsWire:
        return {
            "calls": self.calls,
            "bytes": self.bytes,
            "exposure": self.exposure,
            "cat": self.cat,
        }


WireStr: TypeAlias = str


class SessionReportWire(TypedDict):
    file: str
    session_id: str
    corpus: str
    kind: WireStr
    cwd: str
    responses: int
    compactions: int
    tool_calls: int
    tool_results: int
    result_bytes: int
    exposure_bytes: int
    image_results: int
    image_tokens: int
    image_payload_bytes: int
    sidechain_results: int
    sidechain_bytes: int
    usage: UsageWire
    calls_by_cat: dict[str, int]
    bytes_by_cat: dict[str, int]
    exposure_by_cat: dict[str, int]
    calls_by_tool: dict[str, int]
    bytes_by_tool: dict[str, int]
    exposure_by_tool: dict[str, int]
    order_runs: list[list[str | int]]
    share_calls: dict[str, ShareEntryWire]
    share_bytes: dict[str, ShareEntryWire]
    share_exposure: dict[str, ShareEntryWire]
    dup_calls: int
    dup_call_count: int
    dup_waste_bytes: int
    dup_waste_exposure: int
    replayed_outputs: int
    replayed_out_bytes: int
    norm_repeat_calls: int
    norm_repeat_bytes: int
    norm_repeat_exposure: int
    norm_repeat_by_cat: dict[str, int]
    empty_calls: int
    empty_bytes: int
    empty_exposure: int
    empty_by_cat: dict[str, int]
    avoidable_requests: int
    avoidable_tokens: int
    top_dups: list[TopDupWire]
    top_biggest: list[TopBiggestWire]
    top_replayed: list[TopReplayedWire]
    norm_repeat_examples: list[NormRepeatExampleWire]
    signatures: dict[str, SignatureStatsWire]


def _share(counter: Counter[str], total: int) -> dict[str, ShareEntry]:
    denom = max(total, 1)
    return {k: ShareEntry(v=v, pct=round(100.0 * v / denom, 2)) for k, v in counter.most_common(40)}


@dataclass(frozen=True, slots=True)
class SessionReport:
    """One session's cost accounting. Serialised to JSONL by :mod:`corpus`."""

    file: str
    session_id: str
    corpus: str
    kind: SessionKind
    cwd: str
    responses: int
    compactions: int
    tool_calls: int
    tool_results: int
    result_bytes: int
    exposure_bytes: int
    image_results: int
    image_tokens: int
    image_payload_bytes: int
    sidechain_results: int
    sidechain_bytes: int
    usage: Usage
    calls_by_cat: dict[str, int]
    bytes_by_cat: dict[str, int]
    exposure_by_cat: dict[str, int]
    calls_by_tool: dict[str, int]
    bytes_by_tool: dict[str, int]
    exposure_by_tool: dict[str, int]
    order_runs: list[OrderRun]
    share_calls: dict[str, ShareEntry]
    share_bytes: dict[str, ShareEntry]
    share_exposure: dict[str, ShareEntry]
    dup_calls: int
    dup_call_count: int
    dup_waste_bytes: int
    dup_waste_exposure: int
    replayed_outputs: int
    replayed_out_bytes: int
    norm_repeat_calls: int
    norm_repeat_bytes: int
    norm_repeat_exposure: int
    norm_repeat_by_cat: dict[str, int]
    empty_calls: int
    empty_bytes: int
    empty_exposure: int
    empty_by_cat: dict[str, int]
    avoidable_requests: int
    avoidable_tokens: int
    top_dups: list[TopDupEntry]
    top_biggest: list[TopBiggestEntry]
    top_replayed: list[TopReplayedEntry]
    norm_repeat_examples: list[NormRepeatExample]
    signatures: dict[str, SignatureStats]

    def to_dict(self) -> SessionReportWire:
        return {
            "file": self.file,
            "session_id": self.session_id,
            "corpus": self.corpus,
            "kind": self.kind.value,
            "cwd": self.cwd,
            "responses": self.responses,
            "compactions": self.compactions,
            "tool_calls": self.tool_calls,
            "tool_results": self.tool_results,
            "result_bytes": self.result_bytes,
            "exposure_bytes": self.exposure_bytes,
            "image_results": self.image_results,
            "image_tokens": self.image_tokens,
            "image_payload_bytes": self.image_payload_bytes,
            "sidechain_results": self.sidechain_results,
            "sidechain_bytes": self.sidechain_bytes,
            "usage": self.usage.to_wire(),
            "calls_by_cat": dict(self.calls_by_cat),
            "bytes_by_cat": dict(self.bytes_by_cat),
            "exposure_by_cat": dict(self.exposure_by_cat),
            "calls_by_tool": dict(self.calls_by_tool),
            "bytes_by_tool": dict(self.bytes_by_tool),
            "exposure_by_tool": dict(self.exposure_by_tool),
            "order_runs": [run.to_wire() for run in self.order_runs],
            "share_calls": {k: v.to_wire() for k, v in self.share_calls.items()},
            "share_bytes": {k: v.to_wire() for k, v in self.share_bytes.items()},
            "share_exposure": {k: v.to_wire() for k, v in self.share_exposure.items()},
            "dup_calls": self.dup_calls,
            "dup_call_count": self.dup_call_count,
            "dup_waste_bytes": self.dup_waste_bytes,
            "dup_waste_exposure": self.dup_waste_exposure,
            "replayed_outputs": self.replayed_outputs,
            "replayed_out_bytes": self.replayed_out_bytes,
            "norm_repeat_calls": self.norm_repeat_calls,
            "norm_repeat_bytes": self.norm_repeat_bytes,
            "norm_repeat_exposure": self.norm_repeat_exposure,
            "norm_repeat_by_cat": dict(self.norm_repeat_by_cat),
            "empty_calls": self.empty_calls,
            "empty_bytes": self.empty_bytes,
            "empty_exposure": self.empty_exposure,
            "empty_by_cat": dict(self.empty_by_cat),
            "avoidable_requests": self.avoidable_requests,
            "avoidable_tokens": self.avoidable_tokens,
            "top_dups": [entry.to_wire() for entry in self.top_dups],
            "top_biggest": [entry.to_wire() for entry in self.top_biggest],
            "top_replayed": [entry.to_wire() for entry in self.top_replayed],
            "norm_repeat_examples": [entry.to_wire() for entry in self.norm_repeat_examples],
            "signatures": {k: v.to_wire() for k, v in self.signatures.items()},
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @staticmethod
    def from_json(line: str) -> SessionReport:
        wire = parse_json_object(line)
        if wire is None:
            raise ValueError("expected JSON object for SessionReport")
        return _from_wire(wire)


def _waste_stats(
    sig_calls: Counter[str],
    sig_bytes: Counter[str],
    sig_exposure: Counter[str],
    text_calls: Counter[str],
    text_bytes: Counter[str],
) -> tuple[list[str], int, int, list[str], int]:
    """Duplicate-call and byte-identical-replay waste.

    Bytes are counted as "the copies after the first one", which is the only
    part that is pure waste: the first copy carried the information.
    """
    dup_sigs = [s for s, count in sig_calls.items() if count > 1]
    dup_waste_bytes = sum(sig_bytes[s] - sig_bytes[s] // sig_calls[s] for s in dup_sigs)
    dup_waste_exposure = int(
        sum(sig_exposure[s] * (sig_calls[s] - 1) / sig_calls[s] for s in dup_sigs)
    )
    replayed = [d for d, count in text_calls.items() if count > 1]
    replayed_bytes = sum(text_bytes[d] - text_bytes[d] // text_calls[d] for d in replayed)
    return dup_sigs, dup_waste_bytes, dup_waste_exposure, replayed, replayed_bytes


def _avoidable_requests(read: SessionRead, informative: list[bool]) -> tuple[list[int], int]:
    """Requests whose every tool result carried no new information.

    These re-sent the whole conversation to discover nothing changed, so their
    own ``usage`` row is the bill for them.
    """
    by_response: dict[int, list[bool]] = {}
    for index, result in enumerate(read.results):
        by_response.setdefault(result.responses_before, []).append(informative[index])
    avoidable = [index for index, flags in by_response.items() if not any(flags)]
    tokens = 0
    for index in avoidable:
        # a result is tagged with the responses seen BEFORE it, so the request
        # that asked for it sits at index - 1 in the usage list
        previous = index - 1
        if 0 <= previous < len(read.usage):
            tokens += read.usage[previous].billed
    return avoidable, tokens


def _collect_order_runs(results: list[Result]) -> tuple[Counter[str], list[OrderRun]]:
    call_cat: Counter[str] = Counter()
    runs: list[tuple[str, int]] = []
    for result in results:
        cat = result.call.category
        call_cat[cat] += 1
        if runs and runs[-1][0] == cat and runs[-1][1] < 60:
            runs[-1] = (cat, runs[-1][1] + 1)
        else:
            runs.append((cat, 1))
    return call_cat, [OrderRun(category=cat, count=count) for cat, count in runs]


@dataclass(slots=True)
class _ResultLedger:
    bytes_by_cat: Counter[str] = field(default_factory=Counter)
    exposure_by_cat: Counter[str] = field(default_factory=Counter)
    calls_by_cat: Counter[str] = field(default_factory=Counter)
    bytes_by_tool: Counter[str] = field(default_factory=Counter)
    exposure_by_tool: Counter[str] = field(default_factory=Counter)
    sig_bytes: Counter[str] = field(default_factory=Counter)
    sig_calls: Counter[str] = field(default_factory=Counter)
    sig_exposure: Counter[str] = field(default_factory=Counter)
    sig_cat: dict[str, str] = field(default_factory=dict)
    text_bytes: Counter[str] = field(default_factory=Counter)
    text_calls: Counter[str] = field(default_factory=Counter)
    norm_repeat_by_cat: Counter[str] = field(default_factory=Counter)
    empty_by_cat: Counter[str] = field(default_factory=Counter)
    informative: list[bool] = field(default_factory=list)
    biggest: list[TopBiggestEntry] = field(default_factory=list)
    norm_repeat_calls: int = 0
    norm_repeat_bytes: int = 0
    norm_repeat_exposure: int = 0
    empty_calls: int = 0
    empty_bytes: int = 0
    empty_exposure: int = 0
    total_result_bytes: int = 0
    total_exposure: int = 0
    image_results: int = 0
    image_tokens: int = 0
    image_payload_bytes: int = 0


def _accumulate_results(results: list[Result], total_responses: int) -> _ResultLedger:
    ledger = _ResultLedger()
    seen_norm: set[str] = set()
    for result in results:
        cat = result.call.category
        size = result.size
        remaining = max(0, total_responses - result.responses_before)
        exposure = size * remaining
        ledger.total_result_bytes += size
        ledger.total_exposure += exposure
        if result.image_tokens:
            ledger.image_results += 1
            ledger.image_tokens += result.image_tokens
            ledger.image_payload_bytes += result.image_payload
        ledger.bytes_by_cat[cat] += size
        ledger.exposure_by_cat[cat] += exposure
        ledger.calls_by_cat[cat] += 1
        tool = result.call.tool
        ledger.bytes_by_tool[tool] += size
        ledger.exposure_by_tool[tool] += exposure
        sig = result.call.signature
        ledger.sig_bytes[sig] += size
        ledger.sig_calls[sig] += 1
        ledger.sig_exposure[sig] += exposure
        ledger.sig_cat.setdefault(sig, cat)
        _record_text_novelty(ledger, seen_norm, result.text, cat, size, exposure)
        ledger.biggest.append(
            TopBiggestEntry(bytes=size, cat=cat, tool=tool, sig=sig[:180], later=remaining)
        )
    ledger.biggest.sort(
        key=lambda e: (e.bytes, e.cat, e.tool, e.sig, e.later),
        reverse=True,
    )
    return ledger


def _record_text_novelty(
    ledger: _ResultLedger,
    seen_norm: set[str],
    text: str,
    cat: str,
    size: int,
    exposure: int,
) -> None:
    digest = _digest(text) if text else ""
    norm = normalize_output(text)
    digest_norm = _digest(norm) if norm else EMPTY_DIGEST
    if digest:
        ledger.text_bytes[digest] += size
        ledger.text_calls[digest] += 1
    was_new = digest_norm != EMPTY_DIGEST and digest_norm not in seen_norm
    ledger.informative.append(was_new)
    if digest_norm == EMPTY_DIGEST:
        ledger.empty_calls += 1
        ledger.empty_bytes += size
        ledger.empty_exposure += exposure
        ledger.empty_by_cat[cat] += exposure
    if digest_norm in seen_norm:
        ledger.norm_repeat_calls += 1
        ledger.norm_repeat_bytes += size
        ledger.norm_repeat_exposure += exposure
        ledger.norm_repeat_by_cat[cat] += exposure
    else:
        seen_norm.add(digest_norm)


def analyze_session(read: SessionRead, file: Path, corpus: str, kind: SessionKind) -> SessionReport:
    """Turn one transcript pass into the metric row."""
    total_responses = read.responses
    tool_calls: Counter[str] = Counter()
    cat_calls: Counter[str] = Counter()
    for result in read.results:
        tool_calls[result.call.tool] += 1
        cat_calls[result.call.category] += 1

    call_cat, order_runs = _collect_order_runs(read.results)
    ledger = _accumulate_results(read.results, total_responses)

    dup_sigs, dup_waste_bytes, dup_waste_exposure, replayed, replayed_out_bytes = _waste_stats(
        ledger.sig_calls,
        ledger.sig_bytes,
        ledger.sig_exposure,
        ledger.text_calls,
        ledger.text_bytes,
    )
    avoidable, avoidable_tokens = _avoidable_requests(read, ledger.informative)

    return SessionReport(
        file=str(file),
        session_id=file.name.rsplit(".", 1)[0],
        corpus=corpus,
        kind=kind,
        cwd=read.cwd,
        responses=total_responses,
        compactions=read.compactions,
        tool_calls=sum(tool_calls.values()),
        tool_results=len(read.results),
        result_bytes=ledger.total_result_bytes,
        exposure_bytes=ledger.total_exposure,
        image_results=ledger.image_results,
        image_tokens=ledger.image_tokens,
        image_payload_bytes=ledger.image_payload_bytes,
        sidechain_results=read.sidechain_results,
        sidechain_bytes=read.sidechain_bytes,
        usage=sum_usage(read.usage),
        calls_by_cat=dict(call_cat),
        bytes_by_cat=dict(ledger.bytes_by_cat),
        exposure_by_cat=dict(ledger.exposure_by_cat),
        calls_by_tool=dict(tool_calls),
        bytes_by_tool=dict(ledger.bytes_by_tool),
        exposure_by_tool=dict(ledger.exposure_by_tool),
        order_runs=order_runs,
        share_calls=_share(cat_calls, sum(cat_calls.values())),
        share_bytes=_share(ledger.bytes_by_cat, ledger.total_result_bytes),
        share_exposure=_share(ledger.exposure_by_cat, ledger.total_exposure),
        dup_calls=len(dup_sigs),
        dup_call_count=sum(c for c in ledger.sig_calls.values() if c > 1),
        dup_waste_bytes=dup_waste_bytes,
        dup_waste_exposure=dup_waste_exposure,
        replayed_outputs=len(replayed),
        replayed_out_bytes=replayed_out_bytes,
        norm_repeat_calls=ledger.norm_repeat_calls,
        norm_repeat_bytes=ledger.norm_repeat_bytes,
        norm_repeat_exposure=ledger.norm_repeat_exposure,
        norm_repeat_by_cat=dict(ledger.norm_repeat_by_cat),
        empty_calls=ledger.empty_calls,
        empty_bytes=ledger.empty_bytes,
        empty_exposure=ledger.empty_exposure,
        empty_by_cat=dict(ledger.empty_by_cat),
        avoidable_requests=len(avoidable),
        avoidable_tokens=avoidable_tokens,
        top_dups=[
            TopDupEntry(
                sig=s[:200],
                cat=ledger.sig_cat.get(s, "?"),
                calls=ledger.sig_calls[s],
                bytes=ledger.sig_bytes[s],
                exposure=ledger.sig_exposure[s],
                redundant_exposure=int(
                    ledger.sig_exposure[s] * (ledger.sig_calls[s] - 1) / ledger.sig_calls[s]
                ),
            )
            for s in sorted(dup_sigs, key=lambda s: -ledger.sig_exposure[s])[:10]
        ],
        top_biggest=ledger.biggest[:10],
        top_replayed=[
            TopReplayedEntry(bytes=ledger.text_bytes[d], calls=ledger.text_calls[d])
            for d in sorted(replayed, key=lambda d: -ledger.text_bytes[d])[:10]
        ],
        norm_repeat_examples=[
            NormRepeatExample(cat=c, exposure=v)
            for c, v in ledger.norm_repeat_by_cat.most_common(12)
        ],
        signatures={
            s: SignatureStats(
                calls=ledger.sig_calls[s],
                bytes=ledger.sig_bytes[s],
                exposure=ledger.sig_exposure[s],
                cat=ledger.sig_cat.get(s, "?"),
            )
            for s in ledger.sig_calls
        },
    )


def sum_usage(rows: Iterable[Usage]) -> Usage:
    items = list(rows)
    return Usage(
        input=sum(u.input for u in items),
        cache_read=sum(u.cache_read for u in items),
        cache_write=sum(u.cache_write for u in items),
        output=sum(u.output for u in items),
        peak_context=max((u.peak_context for u in items), default=0),
    )


def _parse_report_usage(raw: WireMap | None) -> Usage:
    if raw is None:
        return Usage()
    return Usage(
        input=raw.integer("input"),
        cache_read=raw.integer("cache_read"),
        cache_write=raw.integer("cache_write"),
        output=raw.integer("output"),
        peak_context=raw.integer("peak_context"),
    )


def _parse_order_runs(raw: WireMap) -> list[OrderRun]:
    out: list[OrderRun] = []
    for item in raw.items("order_runs"):
        if isinstance(item, list) and len(item) >= 2:
            cat, count = item[0], item[1]
            if isinstance(cat, str) and isinstance(count, int | float):
                out.append(OrderRun(category=cat, count=int(count)))
    return out


def _parse_shares(raw: WireMap, key: str) -> dict[str, ShareEntry]:
    out: dict[str, ShareEntry] = {}
    for name, entry in raw.child_map(key).items():
        pct_val = entry.number("pct")
        out[name] = ShareEntry(v=entry.integer("v"), pct=pct_val if pct_val is not None else 0.0)
    return out


def _parse_top_dups(raw: WireMap) -> list[TopDupEntry]:
    return [
        TopDupEntry(
            sig=entry.text("sig"),
            cat=entry.text("cat", "?"),
            calls=entry.integer("calls"),
            bytes=entry.integer("bytes"),
            exposure=entry.integer("exposure"),
            redundant_exposure=entry.integer("redundant_exposure"),
        )
        for entry in raw.child_list("top_dups")
    ]


def _parse_top_biggest(raw: WireMap) -> list[TopBiggestEntry]:
    return [
        TopBiggestEntry(
            bytes=entry.integer("bytes"),
            cat=entry.text("cat", "?"),
            tool=entry.text("tool"),
            sig=entry.text("sig"),
            later=entry.integer("later"),
        )
        for entry in raw.child_list("top_biggest")
    ]


def _parse_top_replayed(raw: WireMap) -> list[TopReplayedEntry]:
    return [
        TopReplayedEntry(bytes=entry.integer("bytes"), calls=entry.integer("calls"))
        for entry in raw.child_list("top_replayed")
    ]


def _parse_norm_repeat_examples(raw: WireMap) -> list[NormRepeatExample]:
    return [
        NormRepeatExample(cat=entry.text("cat"), exposure=entry.integer("exposure"))
        for entry in raw.child_list("norm_repeat_examples")
    ]


def _parse_signatures(raw: WireMap) -> dict[str, SignatureStats]:
    return {
        sig: SignatureStats(
            calls=entry.integer("calls"),
            bytes=entry.integer("bytes"),
            exposure=entry.integer("exposure"),
            cat=entry.text("cat", "?"),
        )
        for sig, entry in raw.child_map("signatures").items()
    }


def _from_wire(raw: WireMap) -> SessionReport:
    return SessionReport(
        file=raw.coerce_text("file"),
        session_id=raw.coerce_text("session") or raw.coerce_text("session_id"),
        corpus=raw.coerce_text("corpus"),
        kind=SessionKind.parse(raw.coerce_text("kind", SessionKind.MAIN.value)),
        cwd=raw.coerce_text("cwd"),
        responses=raw.integer("responses"),
        compactions=raw.integer("compactions"),
        tool_calls=raw.integer("tool_calls"),
        tool_results=raw.integer("tool_results"),
        result_bytes=raw.integer("result_bytes"),
        exposure_bytes=raw.integer("exposure_bytes"),
        image_results=raw.integer("image_results"),
        image_tokens=raw.integer("image_tokens"),
        image_payload_bytes=raw.integer("image_payload_bytes"),
        sidechain_results=raw.integer("sidechain_results"),
        sidechain_bytes=raw.integer("sidechain_bytes"),
        usage=_parse_report_usage(raw.child("usage")),
        calls_by_cat=raw.int_map("calls_by_cat"),
        bytes_by_cat=raw.int_map("bytes_by_cat"),
        exposure_by_cat=raw.int_map("exposure_by_cat"),
        calls_by_tool=raw.int_map("calls_by_tool"),
        bytes_by_tool=raw.int_map("bytes_by_tool"),
        exposure_by_tool=raw.int_map("exposure_by_tool"),
        order_runs=_parse_order_runs(raw),
        share_calls=_parse_shares(raw, "share_calls"),
        share_bytes=_parse_shares(raw, "share_bytes"),
        share_exposure=_parse_shares(raw, "share_exposure"),
        dup_calls=raw.integer("dup_calls"),
        dup_call_count=raw.integer("dup_call_count"),
        dup_waste_bytes=raw.integer("dup_waste_bytes"),
        dup_waste_exposure=raw.integer("dup_waste_exposure"),
        replayed_outputs=raw.integer("replayed_outputs"),
        replayed_out_bytes=raw.integer("replayed_out_bytes"),
        norm_repeat_calls=raw.integer("norm_repeat_calls"),
        norm_repeat_bytes=raw.integer("norm_repeat_bytes"),
        norm_repeat_exposure=raw.integer("norm_repeat_exposure"),
        norm_repeat_by_cat=raw.int_map("norm_repeat_by_cat"),
        empty_calls=raw.integer("empty_calls"),
        empty_bytes=raw.integer("empty_bytes"),
        empty_exposure=raw.integer("empty_exposure"),
        empty_by_cat=raw.int_map("empty_by_cat"),
        avoidable_requests=raw.integer("avoidable_requests"),
        avoidable_tokens=raw.integer("avoidable_tokens"),
        top_dups=_parse_top_dups(raw),
        top_biggest=_parse_top_biggest(raw),
        top_replayed=_parse_top_replayed(raw),
        norm_repeat_examples=_parse_norm_repeat_examples(raw),
        signatures=_parse_signatures(raw),
    )


def from_dict(raw: Mapping[str, JsonValue]) -> SessionReport:
    """Rebuild a report from JSONL, tolerant of fields a newer writer added."""
    return _from_wire(WireMap(raw))


__all__ = [
    "BYTES_PER_TOKEN",
    "BlockType",
    "Call",
    "DEFAULT_IMAGE_TOKENS",
    "EMPTY_DIGEST",
    "ImagePart",
    "ImageSource",
    "NormRepeatExample",
    "OrderRun",
    "RawJsonPart",
    "RecordType",
    "Result",
    "ResultPart",
    "SessionKind",
    "SessionRead",
    "SessionReport",
    "SessionReportWire",
    "ShareEntry",
    "SignatureStats",
    "TextPart",
    "ToolInput",
    "ToolResultBlock",
    "ToolUseBlock",
    "TopBiggestEntry",
    "TopDupEntry",
    "TopReplayedEntry",
    "TranscriptMessage",
    "TranscriptRecord",
    "Usage",
    "analyze_session",
    "category_for",
    "coarse",
    "filekey",
    "from_dict",
    "image_tokens",
    "iter_records",
    "normalize_signature",
    "read_session",
    "result_bytes",
    "result_detail",
    "result_text",
    "sum_usage",
]
