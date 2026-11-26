"""Read Berkeley Function Calling Leaderboard data shipped in the ``bfcl-eval`` package.

BFCL files are JSON Lines despite the ``.json`` extension. Function docs use
Gorilla's type names ("dict", "float", "tuple", ...); ``convert_schema`` maps
them to JSON Schema so chat templates render valid tool schemas.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any

# Gorilla/BFCL type names -> JSON Schema types (mirrors BFCL's own OpenAI conversion)
TYPE_MAP = {
    "integer": "integer", "number": "number", "float": "number", "double": "number",
    "string": "string", "char": "string", "String": "string", "any": "string", "Any": "string",
    "boolean": "boolean", "bool": "boolean",
    "array": "array", "list": "array", "tuple": "array", "ArrayList": "array", "Array": "array",
    "Queue": "array", "Stack": "array",
    "dict": "object", "object": "object", "HashMap": "object", "Hashtable": "object",
    "byte": "integer", "short": "integer", "long": "integer", "Bigint": "integer",
}
_LITERAL_KEYS = {"default", "enum", "example", "examples", "const", "description", "required"}

# class name -> doc file in <data>/multi_turn_func_doc/
MULTI_TURN_DOC_FILES = {
    "GorillaFileSystem": "gorilla_file_system.json",
    "MathAPI": "math_api.json",
    "MessageAPI": "message_api.json",
    "TwitterAPI": "posting_api.json",
    "TicketAPI": "ticket_api.json",
    "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json",
    "VehicleControlAPI": "vehicle_control.json",
}


def convert_schema(node: Any) -> Any:
    if isinstance(node, list):
        return [convert_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k == "type" and isinstance(v, str):
            out[k] = TYPE_MAP.get(v, v)
        elif k == "properties" and isinstance(v, dict):
            out[k] = {name: convert_schema(sub) for name, sub in v.items()}
        elif k in _LITERAL_KEYS:
            out[k] = v
        else:
            out[k] = convert_schema(v)
    return out


def tool_name(name: str) -> str:
    """OpenAI-style tool names cannot contain dots; BFCL replaces them with underscores."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


def bfcl_function_to_tool(fn: dict) -> dict:
    params = fn.get("parameters") or {"type": "dict", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": tool_name(fn["name"]),
            "description": fn.get("description", ""),
            "parameters": convert_schema(params),
        },
    }


def question_messages(question: Any) -> list[dict]:
    """First turn of a BFCL question as a list of chat messages."""
    if isinstance(question, str):
        return [{"role": "user", "content": question}]
    if isinstance(question, list) and question:
        if isinstance(question[0], list):
            return [dict(m) for m in question[0]]
        if isinstance(question[0], dict):
            return [dict(m) for m in question]
    raise ValueError(f"unrecognised BFCL question format: {str(question)[:200]}")


def find_bfcl_data_dir(explicit: str | Path | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            raise FileNotFoundError(f"BFCL data dir not found: {p}")
        return p
    for mod in ("bfcl_eval", "bfcl"):
        spec = importlib.util.find_spec(mod)
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                d = Path(loc) / "data"
                if d.is_dir():
                    return d
    raise FileNotFoundError("BFCL data not found: `pip install bfcl-eval` or pass --bfcl-data-dir")


def _version_of(p: Path) -> int:
    m = re.match(r"BFCL_v(\d+)_", p.name)
    return int(m.group(1)) if m else -1


def find_bfcl_file(data_dir: Path, category: str) -> Path:
    """Highest-version file for exactly this category (not live_*, parallel_*, ...)."""
    def matching(suffix: str) -> list[Path]:
        pat = re.compile(rf"^BFCL_v\d+_{re.escape(category)}{suffix}\.json$")
        return [p for p in data_dir.glob("BFCL_v*.json") if pat.match(p.name)]

    candidates = matching("") or matching("_python")
    if not candidates:
        avail = sorted(p.name for p in data_dir.glob("BFCL_v*.json"))
        raise FileNotFoundError(f"no BFCL file for category {category!r} in {data_dir}; available: {avail}")
    return max(candidates, key=lambda p: (_version_of(p), p.name))


def load_bfcl_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def id_sort_key(entry_id: str) -> tuple:
    m = re.match(r"^(.*?)(\d+)$", entry_id)
    return (m.group(1), int(m.group(2))) if m else (entry_id, -1)


def load_func_docs(data_dir: Path, involved_classes: list[str]) -> list[dict]:
    doc_dir = data_dir / "multi_turn_func_doc"
    docs: list[dict] = []
    for cls in involved_classes:
        fname = MULTI_TURN_DOC_FILES.get(cls)
        if fname is None:
            raise KeyError(f"no function-doc file known for class {cls!r}")
        docs.extend(load_bfcl_jsonl(doc_dir / fname))
    return docs
