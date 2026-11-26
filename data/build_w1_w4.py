"""Build W1-W4 prompt sets as JSONL with stable IDs and a fixed seed.

  W1 open chat        MT-Bench first turns            (80,  max 512 new tokens)
  W2 code             HumanEval prompts               (164, max 512)
  W3 single tool call BFCL simple + multiple           (200, max 256)
  W4 JSON extraction  script-generated text + schema  (150, max 256)

Every record: {"id", "workload", "messages", "tools", "max_new_tokens", "meta"}.

    python -m data.build_w1_w4                    # downloads MT-Bench/HumanEval, reads BFCL from bfcl-eval
    python -m data.build_w1_w4 --only W4          # just the synthetic set
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Callable

from data.bfcl_utils import (
    bfcl_function_to_tool,
    find_bfcl_data_dir,
    find_bfcl_file,
    id_sort_key,
    load_bfcl_jsonl,
    question_messages,
)
from data.utils import describe_prompts, download_cached, print_description, update_manifest
from src.common import ROOT, read_jsonl, sha256_file, write_jsonl

MT_BENCH_URL = "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"
HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
DEFAULT_SEED = 20261103
MAX_NEW = {"W1": 512, "W2": 512, "W3": 256, "W4": 256}


# --------------------------------------------------------------------- W1 / W2
def load_mt_bench(path: Path) -> list[dict]:
    recs = []
    for q in sorted(read_jsonl(path), key=lambda q: int(q["question_id"])):
        qid = int(q["question_id"])
        recs.append({
            "id": f"w1-{qid:03d}",
            "workload": "W1",
            "messages": [{"role": "user", "content": q["turns"][0]}],
            "tools": None,
            "max_new_tokens": MAX_NEW["W1"],
            "meta": {"source": "mt_bench", "question_id": qid, "category": q.get("category")},
        })
    return recs


HUMANEVAL_TEMPLATE = (
    "Complete the following Python function. Return the complete function in a single "
    "Python code block.\n\n```python\n{prompt}```"
)


def load_humaneval(path: Path) -> list[dict]:
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    recs = []
    for row in sorted(rows, key=lambda r: int(r["task_id"].split("/")[-1])):
        num = int(row["task_id"].split("/")[-1])
        recs.append({
            "id": f"w2-{num:03d}",
            "workload": "W2",
            "messages": [{"role": "user", "content": HUMANEVAL_TEMPLATE.format(prompt=row["prompt"])}],
            "tools": None,
            "max_new_tokens": MAX_NEW["W2"],
            "meta": {"source": "humaneval", "task_id": row["task_id"], "entry_point": row.get("entry_point")},
        })
    return recs


# ------------------------------------------------------------------------- W3
def _safe_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


def bfcl_entry_to_record(entry: dict, category: str) -> dict:
    tools = [bfcl_function_to_tool(fn) for fn in entry["function"]]
    return {
        "id": f"w3-{_safe_id(entry['id'])}",
        "workload": "W3",
        "messages": question_messages(entry["question"]),
        "tools": tools,
        "max_new_tokens": MAX_NEW["W3"],
        "meta": {"source": "bfcl", "category": category, "bfcl_id": entry["id"], "n_tools": len(tools)},
    }


def build_w3(simple: list[dict], multiple: list[dict], n: int = 200, seed: int = DEFAULT_SEED) -> list[dict]:
    rng = random.Random(seed)
    simple = sorted(simple, key=lambda e: id_sort_key(e["id"]))
    multiple = sorted(multiple, key=lambda e: id_sort_key(e["id"]))
    n_simple = min(n // 2, len(simple))
    n_multiple = min(n - n_simple, len(multiple))
    n_simple = min(n - n_multiple, len(simple))  # top up from simple if multiple is short
    chosen_s = rng.sample(simple, n_simple)
    chosen_m = rng.sample(multiple, n_multiple)
    recs = [bfcl_entry_to_record(e, "simple") for e in chosen_s]
    recs += [bfcl_entry_to_record(e, "multiple") for e in chosen_m]
    return sorted(recs, key=lambda r: r["id"])


# ------------------------------------------------------------------------- W4
FIRST = ["Alice", "Bilal", "Chen", "Diego", "Elena", "Farah", "Gustav", "Hana", "Ivan", "Jun", "Kofi", "Lena",
         "Mateo", "Nadia", "Omar", "Priya", "Quentin", "Rosa", "Sven", "Tara", "Uma", "Victor", "Wen", "Ximena",
         "Yusuf", "Zoe"]
LAST = ["Andersen", "Banerjee", "Costa", "Dubois", "Eriksen", "Fischer", "Garcia", "Haddad", "Ito", "Jensen",
        "Kowalski", "Liu", "Moreau", "Nakamura", "Okafor", "Petrov", "Quinn", "Rossi", "Silva", "Tanaka"]
CITIES = ["Lisbon", "Nairobi", "Osaka", "Toronto", "Berlin", "Austin", "Bangalore", "Melbourne", "Oslo", "Lima",
          "Seoul", "Dublin"]
COMPANIES = ["Northwind Labs", "Bluefin Analytics", "Cedar Robotics", "Helios Energy", "Quartz Health",
             "Atlas Freight", "Juniper Software", "Kestrel Bio", "Mosaic Retail", "Orbit Media"]
PRODUCTS = ["CloudSync", "DataVault", "PixelPro", "TaskPilot", "MeshRouter", "LedgerLite", "VoiceDesk"]
ISSUES = ["crashes on startup", "shows a blank screen after login", "cannot export reports to CSV",
          "double-charges on renewal", "loses settings after the update", "times out when uploading large files"]
TITLES = ["quarterly planning review", "design sync", "budget kickoff", "incident retrospective",
          "customer onboarding call", "hiring committee"]
AIRPORTS = ["SFO", "JFK", "LHR", "CDG", "NRT", "SIN", "DXB", "FRA", "AMS", "SEA", "BOS", "ORD", "BLR", "SYD"]
TAGS = ["wireless", "refurbished", "bestseller", "eco", "limited-edition", "bundle", "clearance"]
ITEM_NAMES = ["noise-cancelling headphones", "standing desk", "espresso grinder", "trail backpack",
              "mechanical keyboard", "smart thermostat"]

W4_PROMPT = (
    "Extract the information in the text below into a JSON object that conforms to this JSON Schema. "
    "Reply with the JSON object only, no explanation.\n\n"
    "JSON Schema:\n{schema}\n\nText:\n{text}"
)


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or list(props),
            "additionalProperties": False}


def _date(rng: random.Random) -> str:
    return (dt.date(2026, 1, 1) + dt.timedelta(days=rng.randint(0, 364))).isoformat()


def _name(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _email(name: str, domain: str) -> str:
    return f"{name.lower().replace(' ', '.')}@{re.sub(r'[^a-z]', '', domain.lower())}.com"


def _contact(rng: random.Random) -> tuple[str, dict, dict]:
    name, company, city = _name(rng), rng.choice(COMPANIES), rng.choice(CITIES)
    exp = {"name": name, "email": _email(name, company),
           "phone": f"+1-{rng.randint(200, 989)}-{rng.randint(200, 999)}-{rng.randint(1000, 9999)}",
           "company": company, "city": city}
    templates = [
        "Hi, this is {name} from {company} in {city}. You can reach me at {email} or call {phone}.",
        "New lead: {name} ({company}, based in {city}). Email {email}; phone {phone}.",
        "Please add {name} to the CRM. Works at {company}, {city} office. Contact: {phone} / {email}.",
    ]
    schema = _obj({k: {"type": "string"} for k in exp})
    return rng.choice(templates).format(**exp), schema, exp


def _invoice(rng: random.Random) -> tuple[str, dict, dict]:
    items = [{"sku": f"SKU-{rng.randint(1000, 9999)}", "quantity": rng.randint(1, 20)}
             for _ in range(rng.randint(1, 3))]
    exp = {"invoice_id": f"INV-{rng.randint(10000, 99999)}", "customer": rng.choice(COMPANIES),
           "currency": rng.choice(["USD", "EUR", "GBP", "JPY"]), "amount": round(rng.uniform(50, 20000), 2),
           "due_date": _date(rng), "items": items}
    items_text = ", ".join(f"{i['quantity']} x {i['sku']}" for i in items)
    templates = [
        "Invoice {invoice_id} for {customer}: {items_text}. Total due {currency} {amount:.2f} by {due_date}.",
        "{customer} was billed {amount:.2f} {currency} on invoice {invoice_id} (due {due_date}). "
        "Line items: {items_text}.",
    ]
    schema = _obj({
        "invoice_id": {"type": "string"}, "customer": {"type": "string"},
        "currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY"]}, "amount": {"type": "number"},
        "due_date": {"type": "string", "format": "date"},
        "items": {"type": "array", "items": _obj({"sku": {"type": "string"}, "quantity": {"type": "integer"}})},
    })
    return rng.choice(templates).format(items_text=items_text, **exp), schema, exp


def _meeting(rng: random.Random) -> tuple[str, dict, dict]:
    attendees = rng.sample([f"{f} {l}" for f in FIRST[:8] for l in LAST[:4]], rng.randint(2, 4))
    exp = {"title": rng.choice(TITLES), "date": _date(rng),
           "start_time": f"{rng.randint(8, 17):02d}:{rng.choice(['00', '15', '30', '45'])}",
           "duration_minutes": rng.choice([15, 30, 45, 60, 90]), "location": rng.choice(CITIES + ["Zoom"]),
           "attendees": attendees}
    templates = [
        "Let's hold the {title} on {date} at {start_time} for {duration_minutes} minutes in {location}. "
        "Invited: {attendees_text}.",
        "Calendar: {title} | {date} {start_time} | {duration_minutes} min | {location} | with {attendees_text}",
    ]
    schema = _obj({
        "title": {"type": "string"}, "date": {"type": "string", "format": "date"},
        "start_time": {"type": "string", "pattern": "^[0-2][0-9]:[0-5][0-9]$"},
        "duration_minutes": {"type": "integer"}, "location": {"type": "string"},
        "attendees": {"type": "array", "items": {"type": "string"}},
    })
    return rng.choice(templates).format(attendees_text=", ".join(attendees), **exp), schema, exp


def _ticket(rng: random.Random) -> tuple[str, dict, dict]:
    name = _name(rng)
    exp = {"ticket_id": f"TCK-{rng.randint(1000, 9999)}", "product": rng.choice(PRODUCTS),
           "severity": rng.choice(["low", "medium", "high", "critical"]), "summary": rng.choice(ISSUES),
           "customer_email": _email(name, rng.choice(COMPANIES))}
    templates = [
        "Ticket {ticket_id} ({severity} severity): customer {customer_email} reports that {product} {summary}.",
        "From {customer_email}: '{product} {summary}.' Logged as {ticket_id}, severity {severity}.",
    ]
    schema = _obj({
        "ticket_id": {"type": "string"}, "product": {"type": "string"},
        "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
        "summary": {"type": "string"}, "customer_email": {"type": "string"},
    })
    return rng.choice(templates).format(**exp), schema, exp


def _flight(rng: random.Random) -> tuple[str, dict, dict]:
    origin, destination = rng.sample(AIRPORTS, 2)
    exp = {"passenger": _name(rng),
           "flight_number": f"{rng.choice(['UA', 'BA', 'LH', 'SQ', 'EK', 'AF', 'NH'])}{rng.randint(10, 999)}",
           "origin": origin, "destination": destination, "date": _date(rng),
           "seat": f"{rng.randint(1, 45)}{rng.choice('ABCDEF')}"}
    templates = [
        "Booking confirmed for {passenger}: flight {flight_number} from {origin} to {destination} on {date}, "
        "seat {seat}.",
        "{passenger} is flying {origin}->{destination} on {flight_number} ({date}). Seat assignment: {seat}.",
    ]
    schema = _obj({k: {"type": "string"} for k in exp})
    return rng.choice(templates).format(**exp), schema, exp


def _product(rng: random.Random) -> tuple[str, dict, dict]:
    tags = rng.sample(TAGS, rng.randint(1, 3))
    exp = {"sku": f"P-{rng.randint(100000, 999999)}", "name": rng.choice(ITEM_NAMES),
           "price": round(rng.uniform(15, 900), 2), "in_stock": rng.random() < 0.6, "tags": tags}
    text = (f"Listing: {exp['name']} (SKU {exp['sku']}) at ${exp['price']:.2f}. "
            f"{'Currently in stock.' if exp['in_stock'] else 'Currently out of stock.'} Tags: {', '.join(tags)}.")
    schema = _obj({"sku": {"type": "string"}, "name": {"type": "string"}, "price": {"type": "number"},
                   "in_stock": {"type": "boolean"}, "tags": {"type": "array", "items": {"type": "string"}}})
    return text, schema, exp


W4_DOMAINS: list[tuple[str, Callable[[random.Random], tuple[str, dict, dict]]]] = [
    ("contact", _contact), ("invoice", _invoice), ("meeting", _meeting),
    ("ticket", _ticket), ("flight", _flight), ("product", _product),
]


def build_w4(n: int = 150, seed: int = DEFAULT_SEED) -> list[dict]:
    rng = random.Random(seed)
    recs = []
    for i in range(n):
        domain, fn = W4_DOMAINS[i % len(W4_DOMAINS)]
        text, schema, expected = fn(rng)
        recs.append({
            "id": f"w4-{i:04d}",
            "workload": "W4",
            "messages": [{"role": "user", "content": W4_PROMPT.format(schema=json.dumps(schema, indent=2), text=text)}],
            "tools": None,
            "max_new_tokens": MAX_NEW["W4"],
            "meta": {"source": "synthetic", "domain": domain, "text": text, "schema": schema, "expected": expected},
        })
    return recs


# ----------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    ap.add_argument("--cache-dir", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--mt-bench-file", help="local MT-Bench question.jsonl (skips download)")
    ap.add_argument("--humaneval-file", help="local HumanEval.jsonl(.gz) (skips download)")
    ap.add_argument("--bfcl-data-dir", help="BFCL data dir (default: from installed bfcl-eval)")
    ap.add_argument("--n-w3", type=int, default=200)
    ap.add_argument("--n-w4", type=int, default=150)
    ap.add_argument("--only", nargs="+", choices=["W1", "W2", "W3", "W4"], default=["W1", "W2", "W3", "W4"])
    args = ap.parse_args(argv)

    out_dir, cache_dir = Path(args.out_dir), Path(args.cache_dir)
    manifest = out_dir / "manifest.json"
    sets: dict[str, tuple[list[dict], dict[str, Any]]] = {}

    if "W1" in args.only:
        p = Path(args.mt_bench_file) if args.mt_bench_file else download_cached(MT_BENCH_URL, cache_dir)
        sets["W1"] = (load_mt_bench(p), {"source": args.mt_bench_file or MT_BENCH_URL, "sha256": sha256_file(p)})
    if "W2" in args.only:
        p = Path(args.humaneval_file) if args.humaneval_file else download_cached(HUMANEVAL_URL, cache_dir)
        sets["W2"] = (load_humaneval(p), {"source": args.humaneval_file or HUMANEVAL_URL, "sha256": sha256_file(p)})
    if "W3" in args.only:
        d = find_bfcl_data_dir(args.bfcl_data_dir)
        fs, fm = find_bfcl_file(d, "simple"), find_bfcl_file(d, "multiple")
        recs = build_w3(load_bfcl_jsonl(fs), load_bfcl_jsonl(fm), args.n_w3, args.seed)
        sets["W3"] = (recs, {"source": [fs.name, fm.name], "sha256": [sha256_file(fs), sha256_file(fm)],
                             "seed": args.seed})
    if "W4" in args.only:
        sets["W4"] = (build_w4(args.n_w4, args.seed), {"source": "synthetic", "seed": args.seed})

    for wl, (recs, info) in sets.items():
        path = out_dir / f"{wl.lower()}.jsonl"
        write_jsonl(path, recs)
        desc = describe_prompts(recs)
        update_manifest(manifest, wl, {**info, "file": path.name, "count": len(recs), "lengths": desc})
        print_description(wl, desc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
