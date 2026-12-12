"""Re-fetch raw tags for the census population and re-derive the lower bound.

The census stored the *classification* of each repository's tags and not the tags
themselves, which made the classifier unauditable after the fact. It was wrong.
Precision markers -- ``fp8``, ``4-bit``, ``int4`` -- were read as evidence of
quantization, but they name a weight format rather than a derivation: a lab that
trains in FP8 and ships in FP8 carries the marker on a from-scratch base. The
set exists to hold artifacts that *cannot* be from-scratch bases, so admitting
those markers inverted its direction, and it did so at the top of the download
distribution, where a handful of first-party flagship releases carry almost all
the weight.

This crawls the listing endpoint again for the tags alone, joins them to the
census by model id, and recomputes the bound both ways. The delta is the
sensitivity analysis; ``tags_audit.json`` is the raw evidence, so the classifier
can be disputed without re-running the crawl.

Read-only, unauthenticated, public metadata only. No weights are fetched.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from census import _classify_tags, NATIVE_PRECISION_TAGS

API = "https://huggingface.co/api/models"
UA = "usenix-sec27-retraction-study (academic measurement; read-only metadata)"
RESULTS = Path(__file__).resolve().parent.parent / "eval" / "results"


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def _next_link(header: str | None) -> str | None:
    """The ``next`` URL from an RFC 5988 Link header, if the hub sent one."""
    for part in (header or "").split(","):
        m = re.match(r'\s*<([^>]+)>\s*;\s*rel="?next"?', part)
        if m:
            return m.group(1)
    return None


def crawl(target: int, delay: float, page: int) -> tuple[dict[str, list], int]:
    params = {"limit": page, "sort": "downloads", "direction": -1,
              "expand[]": ["tags"]}
    url = API + "?" + urllib.parse.urlencode(params, doseq=True)

    tags: dict[str, list] = {}
    pages, t0 = 0, time.time()
    while url and len(tags) < target:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                batch = json.loads(resp.read().decode())
                nxt = _next_link(resp.headers.get("Link"))
        except urllib.error.HTTPError as e:
            print(f"  stop: HTTP {e.code}", file=sys.stderr)
            break
        if not batch:
            break
        for m in batch:
            mid = m.get("id")
            if mid:
                tags[mid] = [str(x) for x in (m.get("tags") or [])]
        pages += 1
        url = nxt
        if pages % 20 == 0:
            print(f"  {len(tags):>7,} models / {pages} pages / "
                  f"{time.time() - t0:5.1f}s", file=sys.stderr, flush=True)
        time.sleep(delay)
    return tags, pages


def audit(census: dict, tags: dict[str, list], requests_issued: int = 0) -> dict:
    rows = census["rows"]
    dl_total = sum(r["downloads"] for r in rows) or 1

    matched, flipped = 0, []
    silent_old = silent_new = 0
    dl_old = dl_new = 0
    # Per-class counts on the corrected classifier. Without these the table's
    # class rows stay pre-audit while its total row is post-audit, and the rows
    # do not sum to their own total.
    by_class_old: dict[str, int] = defaultdict(int)
    by_class_new: dict[str, int] = defaultdict(int)
    for r in rows:
        undeclared = not r["declared_parents"]
        old = r["tag_class"]
        if undeclared and old:
            silent_old += 1
            dl_old += r["downloads"]
            by_class_old[old] += 1
        t = tags.get(r["model_id"])
        if t is None:
            # Unmatched rows keep their original class: the crawl drifted, not
            # the classifier, and assuming a flip we did not observe would
            # overstate the correction.
            if undeclared and old:
                silent_new += 1
                dl_new += r["downloads"]
                by_class_new[old] += 1
            continue
        matched += 1
        new = _classify_tags(t)
        if undeclared and new:
            silent_new += 1
            dl_new += r["downloads"]
            by_class_new[new] += 1
        if undeclared and old and not new:
            flipped.append({"model_id": r["model_id"],
                            "downloads": r["downloads"], "was": old,
                            "precision_markers": sorted(
                                {x.lower() for x in t} & NATIVE_PRECISION_TAGS)})

    flipped.sort(key=lambda x: -x["downloads"])
    dl_flip = sum(f["downloads"] for f in flipped)
    return {
        "provenance": {
            "commit": _commit(), "python": platform.python_version(),
            "platform": platform.platform(),
            "collected_utc": datetime.now(timezone.utc).isoformat(),
            "endpoint": API, "expand": "tags",
            "census_rows": len(rows), "tags_fetched": len(tags),
            "requests_issued": requests_issued,
            "matched": matched,
            "match_rate": matched / len(rows) if rows else 0.0,
            "note": ("unmatched census rows retain their original class; the "
                     "crawl drifted between runs and a flip we did not observe "
                     "is not a flip"),
        },
        "silent": {
            "count_published": silent_old,
            "count_corrected": silent_new,
            "download_share_published": dl_old / dl_total,
            "download_share_corrected": dl_new / dl_total,
            "by_class_published": dict(sorted(by_class_old.items())),
            "by_class_corrected": dict(sorted(by_class_new.items())),
        },
        "reclassified": {
            "n": len(flipped),
            "share_of_count": len(flipped) / silent_old if silent_old else 0.0,
            "share_of_downloads": dl_flip / dl_old if dl_old else 0.0,
            "top": flipped[:25],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=200_000)
    ap.add_argument("--delay", type=float, default=0.3)
    ap.add_argument("--page", type=int, default=1000)
    # Re-derives the audit from the tags already fetched, issuing nothing. The
    # crawl is the expensive and non-reproducible half; the classification is
    # neither, and a reviewer must be able to re-run it.
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()

    census = json.loads((RESULTS / "census.json").read_text())
    cache = RESULTS / "tags_audit.json"
    if a.recompute:
        tags = json.loads(cache.read_text())
        pages = json.loads((RESULTS / "retag.json").read_text())[
            "provenance"]["requests_issued"]
        print(f"retag: recomputing over {len(tags):,} cached tag sets",
              file=sys.stderr)
    else:
        print(f"retag: fetching tags for {a.target:,}", file=sys.stderr)
        tags, pages = crawl(a.target, a.delay, a.page)
        cache.write_text(json.dumps(tags))

    out = audit(census, tags, pages)
    (RESULTS / "retag.json").write_text(json.dumps(out, indent=1) + "\n")

    p, s, f = out["provenance"], out["silent"], out["reclassified"]
    print(f"matched {p['matched']:,}/{p['census_rows']:,} "
          f"({p['match_rate']:.1%})")
    print(f"silent count   {s['count_published']:,} -> {s['count_corrected']:,}")
    print(f"silent dl share {s['download_share_published']:.4%} -> "
          f"{s['download_share_corrected']:.4%}")
    print(f"reclassified {f['n']:,} rows = {f['share_of_count']:.1%} of count, "
          f"{f['share_of_downloads']:.1%} of silent downloads")
    for x in f["top"][:10]:
        print(f"    {x['downloads']:>10,}  {x['model_id']}  {x['precision_markers']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
