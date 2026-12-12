"""Hub-scale lineage census.

Replaces the n=300 pilot in measure_lineage.py. The unlock is the listing
endpoint's ``expand[]=cardData`` parameter, which returns the base_model
relation in the *listing* response: lineage for 1000 models per request rather
than one detail request per model. A 200k-model census is ~200 requests.

Read-only, unauthenticated, public metadata only. No weights are fetched.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import urllib.parse
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

try:
    import requests
except ModuleNotFoundError:  # the classifier below is offline and auditable
    requests = None          # without it; only crawl() needs the network

API = "https://huggingface.co/api/models"
UA = "usenix-sec27-retraction-study (academic measurement; read-only metadata)"

# Tag families that mark a repository as necessarily-derived: a model carrying
# one of these cannot be a from-scratch base whatever else is true of it. Used
# for the LOWER bound on lineage omission.
ADAPTER_TAGS = {"peft", "lora", "adapter", "adapter-transformers", "qlora"}
QUANT_TAGS = {"gguf", "awq", "gptq", "exl2", "exl3", "mlx", "bitsandbytes",
              "quantized", "autoawq", "auto-gptq", "compressed-tensors",
              "aqlm", "hqq", "eetq"}
# Precision markers deliberately NOT in QUANT_TAGS. They name a weight format,
# not a derivation: a lab that trains and ships in FP8 carries "fp8" on a
# from-scratch base. Including them put DeepSeek-R1 and gpt-oss at the top of
# the "cannot be a from-scratch base" list, which is false and inverted the
# direction of the bound the set exists to compute.
NATIVE_PRECISION_TAGS = {"4-bit", "8-bit", "fp8", "int4", "int8"}
MERGE_TAGS = {"merge", "mergekit", "moerge", "frankenmerge", "model_stock",
              "slerp", "dare", "ties"}
DISTILL_TAGS = {"distillation", "distilled", "knowledge-distillation"}


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


@dataclass
class Row:
    model_id: str
    downloads: int
    likes: int
    created_at: str | None
    declared_parents: list
    relation_kinds: list
    tag_class: str          # "" | adapter | quant | merge | distill
    private: bool
    gated: object


def _classify_tags(tags) -> str:
    t = {str(x).lower() for x in (tags or [])}
    # Order matters: a merge of quantized models is reported as a merge.
    if t & MERGE_TAGS:
        return "merge"
    if t & ADAPTER_TAGS:
        return "adapter"
    if t & QUANT_TAGS:
        return "quant"
    if t & DISTILL_TAGS:
        return "distill"
    # base_model:quantized:X style relation tags are also declarations
    for x in t:
        if x.startswith("base_model:quantized"):
            return "quant"
        if x.startswith("base_model:adapter"):
            return "adapter"
        if x.startswith("base_model:merge"):
            return "merge"
    return ""


def _parents(card) -> tuple[list, list]:
    """Declared parents and the relation kinds, from cardData + relation tags."""
    card = card or {}
    bm = card.get("base_model")
    if bm is None:
        parents = []
    elif isinstance(bm, str):
        parents = [bm]
    elif isinstance(bm, list):
        parents = [str(x) for x in bm if x]
    else:
        parents = []
    kinds = []
    br = card.get("base_model_relation")
    if isinstance(br, str):
        kinds = [br]
    return parents, kinds


def crawl(target: int, delay: float, out: Path, page: int = 1000) -> dict:
    sess = requests.Session()
    sess.headers["User-Agent"] = UA
    params = {
        "limit": page,
        "sort": "downloads",
        "direction": -1,
        "expand[]": ["cardData", "downloads", "likes", "tags", "createdAt",
                     "private", "gated"],
    }
    url = API + "?" + urllib.parse.urlencode(params, doseq=True)

    rows: list[Row] = []
    pages = 0
    t0 = time.time()
    while url and len(rows) < target:
        r = sess.get(url, timeout=60)
        if r.status_code != 200:
            print(f"  stop: HTTP {r.status_code}", file=sys.stderr)
            break
        batch = r.json()
        if not batch:
            break
        for m in batch:
            card = m.get("cardData")
            parents, kinds = _parents(card)
            rows.append(Row(
                model_id=m.get("id", ""),
                downloads=int(m.get("downloads") or 0),
                likes=int(m.get("likes") or 0),
                created_at=m.get("createdAt"),
                declared_parents=parents,
                relation_kinds=kinds,
                tag_class=_classify_tags(m.get("tags")),
                private=bool(m.get("private")),
                gated=m.get("gated"),
            ))
        pages += 1
        nxt = r.links.get("next", {}).get("url")
        url = nxt
        if pages % 10 == 0:
            el = time.time() - t0
            print(f"  {len(rows):>7,} models / {pages} pages / {el:5.1f}s",
                  file=sys.stderr, flush=True)
        time.sleep(delay)

    rows = rows[:target]
    snap = {
        "provenance": {
            "commit": _commit(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "endpoint": API,
            "expand": "cardData (lineage read from the listing response)",
            "pages_requested": pages,
            "page_size": page,
            "delay_s": delay,
            "sort": "downloads desc",
            "collected_utc": datetime.now(timezone.utc).isoformat(),
            "caveats": [
                "public read-only metadata; no weights fetched",
                "ranked by downloads; not a uniform sample of the hub",
                "undeclared fraction is an UPPER bound on lineage omission",
                "tag-based derivative detection is a LOWER bound and incomplete",
            ],
        },
        "rows": [asdict(r) for r in rows],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snap))
    return snap


def stats(snap: dict) -> dict:
    rows = snap["rows"]
    n = len(rows)
    declared = [r for r in rows if r["declared_parents"]]
    undeclared = [r for r in rows if not r["declared_parents"]]
    dl_total = sum(r["downloads"] for r in rows) or 1
    silent = [r for r in undeclared if r["tag_class"]]
    by_class = {}
    for c in ("adapter", "quant", "merge", "distill"):
        by_class[c] = sum(1 for r in undeclared if r["tag_class"] == c)
    return {
        "n": n,
        "declared": len(declared),
        "undeclared": len(undeclared),
        "undeclared_fraction": len(undeclared) / n if n else 0.0,
        "undeclared_download_share":
            sum(r["downloads"] for r in undeclared) / dl_total,
        "silent_derivatives": len(silent),
        "silent_fraction": len(silent) / n if n else 0.0,
        "silent_by_class": by_class,
        "silent_download_share":
            sum(r["downloads"] for r in silent) / dl_total,
        "edges_declared": sum(len(r["declared_parents"]) for r in rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=200_000)
    ap.add_argument("--delay", type=float, default=0.3)
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).parent.parent / "eval" / "results" / "census.json")
    a = ap.parse_args()
    print(f"census: target {a.target:,}", file=sys.stderr)
    snap = crawl(a.target, a.delay, a.out)
    s = stats(snap)
    snap["stats"] = s
    a.out.write_text(json.dumps(snap))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
