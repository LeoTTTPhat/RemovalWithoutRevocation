"""Measure the real lineage-declaration rate on a live model hub.

The synthetic study in experiments.py has to STIPULATE how often uploaders omit
their lineage, and reviewers were right that a stipulated parameter carrying an
eight-place macro is not a finding. That parameter is measurable from public
metadata, so this measures it.

The question: of the models on the hub that are derivatives, what fraction
declare a parent? Every model that does not is invisible to a metadata-based
revocation closure, no matter how well the platform executes the takedown.

Method and its limits, stated up front because they bound every number here:

  * Public read-only metadata only. No authentication, no downloads, no
    model weights. The API is the one the hub documents for search.
  * Modest volume with a courteous delay between requests. This is a
    measurement, not a crawl, and it is sized to be re-runnable by a reviewer
    without special access.
  * A model is DECLARED-DERIVATIVE if its metadata carries a base_model
    relation. It is UNDECLARED if it carries none. The hard part is that a
    model with no declared parent may genuinely be a from-scratch base model
    rather than a silent derivative -- so the raw undeclared fraction is an
    UPPER BOUND on omission, and the paper must report it as one. Narrowing it
    requires the weight fingerprinting the paper argues for, which is exactly
    the argument.

Run: python3 measure_lineage.py --pages 8 --out ../out/tables --results ../eval/results
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

API = "https://huggingface.co/api/models"
UA = "usenix-sec27-lineage-measurement/0.1 (academic measurement; contact in paper)"
DELAY_S = 1.0          # courteous spacing between requests
PAGE = 100             # hub's max page size for this endpoint


@dataclass
class Snapshot:
    model_id: str
    downloads: int
    likes: int
    created_at: str
    declared_parents: list
    relation_kinds: list
    tags: list


def _get(url: str, timeout: int = 20) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def collect(pages: int, sort: str = "downloads", detail_delay: float = 0.25) -> list[Snapshot]:
    """List models, then fetch each one's detail record for its lineage.

    The two-step shape is forced by the API and is worth stating, because
    getting it wrong silently produces a headline number of zero. The LIST
    endpoint does not return cardData even with full=true -- its keys are id,
    author, downloads, tags, siblings and so on -- so base_model is simply
    absent there. Reading lineage off the list response yields "no model
    declares a parent", which is a parsing artifact and not a finding. Lineage
    lives only on the per-model endpoint, at cardData.base_model, which is one
    request per model.

    Sorting by downloads deliberately biases toward models that matter: a
    revocation that misses a model nobody pulls is a smaller problem than one
    that misses a model everybody does. The bias is stated rather than
    corrected, and it means these numbers describe the head of the download
    distribution, not the hub as a whole.
    """
    listing: list[dict] = []
    seen = set()
    for page in range(pages):
        q = urllib.parse.urlencode({
            "limit": PAGE, "skip": page * PAGE, "sort": sort, "direction": -1,
        })
        try:
            batch = _get(f"{API}?{q}")
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  listing page {page}: failed ({e}); stopping early")
            break
        if not batch:
            break
        for m in batch:
            mid = m.get("id")
            if mid and mid not in seen:
                seen.add(mid)
                listing.append(m)
        print(f"  listing page {page + 1}/{pages}: {len(listing)} ids")
        time.sleep(DELAY_S)

    out: list[Snapshot] = []
    for i, m in enumerate(listing, 1):
        mid = m["id"]
        try:
            d = _get(f"{API}/{urllib.parse.quote(mid, safe='/')}")
        except (urllib.error.URLError, TimeoutError):
            continue        # counted as not-collected, never as not-declared
        card = d.get("cardData") or {}
        rels = card.get("base_model") or []
        if isinstance(rels, str):
            rels = [rels]
        out.append(Snapshot(
            model_id=mid,
            downloads=int(d.get("downloads") or m.get("downloads") or 0),
            likes=int(d.get("likes") or 0),
            created_at=str(d.get("createdAt") or ""),
            declared_parents=[str(r) for r in rels],
            relation_kinds=[r.get("relation") for r in (d.get("baseModels") or [])
                            if isinstance(r, dict)],
            tags=list(d.get("tags") or []),
        ))
        if i % 50 == 0:
            print(f"  detail {i}/{len(listing)}")
        time.sleep(detail_delay)
    return out


@dataclass
class LineageStats:
    n: int
    declared: int
    undeclared: int
    undeclared_fraction: float
    undeclared_download_share: float
    adapter_like_undeclared: int
    quantized_like_undeclared: int
    merge_like_undeclared: int


# Tag families that betray a derivative even when no parent is declared. These
# are necessarily incomplete -- that incompleteness is why the paper argues for
# fingerprinting -- but each is a lower bound on silent derivation.
ADAPTER_TAGS = {"peft", "lora", "adapter", "adapter-transformers"}
QUANT_TAGS = {"gguf", "awq", "gptq", "quantized", "bitsandbytes", "exl2", "mlx"}
MERGE_TAGS = {"merge", "mergekit", "model-merge", "frankenmerge"}


def analyse(snaps: list[Snapshot]) -> LineageStats:
    n = len(snaps)
    undeclared = [s for s in snaps if not s.declared_parents]
    total_dl = sum(s.downloads for s in snaps) or 1

    def tagged(group: set) -> int:
        return sum(1 for s in undeclared if {t.lower() for t in s.tags} & group)

    return LineageStats(
        n=n,
        declared=n - len(undeclared),
        undeclared=len(undeclared),
        undeclared_fraction=len(undeclared) / n if n else 0.0,
        undeclared_download_share=sum(s.downloads for s in undeclared) / total_dl,
        adapter_like_undeclared=tagged(ADAPTER_TAGS),
        quantized_like_undeclared=tagged(QUANT_TAGS),
        merge_like_undeclared=tagged(MERGE_TAGS),
    )


def table(st: LineageStats, when: str) -> str:
    silent = st.adapter_like_undeclared + st.quantized_like_undeclared + st.merge_like_undeclared
    # Percent strings are built here, not inside the f-string: a literal % is a
    # LaTeX comment, and escaping it inside a format specifier is not valid
    # Python. Precomputing keeps both languages happy.
    pct_declared = f"{(1 - st.undeclared_fraction) * 100:.1f}\\%"
    pct_undeclared = f"{st.undeclared_fraction * 100:.1f}\\%"
    pct_dl = f"{st.undeclared_download_share * 100:.1f}\\%"
    return f"""% GENERATED by code/measure_lineage.py -- do not edit by hand.
% REAL measurement of public hub metadata. Head of the download distribution.
\\begin{{table}}[t]
  \\centering
  \\small
  \\caption{{Declared lineage among the {st.n:,} most-downloaded public models,
  measured {when}. Models carrying no declared parent are invisible to a
  metadata-based revocation closure. The undeclared fraction is an UPPER BOUND
  on omission, because a model with no declared parent may genuinely be trained
  from scratch; the tagged rows are the corresponding LOWER BOUND, counting only
  undeclared models whose own tags identify them as adapters, quantizations or
  merges, and which therefore cannot be from-scratch bases. The gap between the
  bounds is the part that cannot be settled from metadata at all, and is the
  argument for recovering lineage from weights.}}
  \\label{{tab:lineage}}
  \\begin{{tabular}}{{lrr}}
    \\toprule
    & Models & Share \\\\
    \\midrule
    Declares a parent & {st.declared:,} & {pct_declared} \\\\
    Declares none (upper bound on omission) & {st.undeclared:,} & {pct_undeclared} \\\\
    \\midrule
    \\multicolumn{{3}}{{l}}{{\\emph{{Undeclared, but self-identified as derivative:}}}} \\\\
    \\quad adapter / LoRA tags & {st.adapter_like_undeclared:,} & \\\\
    \\quad quantization tags & {st.quantized_like_undeclared:,} & \\\\
    \\quad merge tags & {st.merge_like_undeclared:,} & \\\\
    \\quad any of the above (lower bound) & {silent:,} & \\\\
    \\midrule
    Share of downloads behind undeclared models & & {pct_dl} \\\\
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}
"""


def macros(st: LineageStats, when: str) -> str:
    """Pilot-namespaced, because this run is superseded but still quoted.

    These were once the paper's headline macros. The 200K census replaced them,
    and leaving them under the same names meant a stale pilot figure would
    silently become the headline if macros-real.tex ever failed to regenerate.
    The pilot is still cited -- it is the evidence that scale moved the bounds
    -- so it keeps its own namespace instead of being deleted.
    """
    silent = (st.adapter_like_undeclared + st.quantized_like_undeclared
              + st.merge_like_undeclared)
    return f"""% GENERATED by code/measure_lineage.py -- do not edit by hand.
\\newcommand{{\\pilotN}}{{{st.n:,}}}
\\newcommand{{\\pilotWhen}}{{{when}}}
\\newcommand{{\\pilotUndeclaredPct}}{{{st.undeclared_fraction * 100:.1f}\\%}}
\\newcommand{{\\pilotUndeclaredCount}}{{{st.undeclared:,}}}
\\newcommand{{\\pilotUndeclaredDlShare}}{{{st.undeclared_download_share * 100:.1f}\\%}}
\\newcommand{{\\pilotSilentDerivatives}}{{{silent:,}}}
"""


def provenance(pages: int) -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:  # noqa: BLE001
        commit = "not a git repository"
    return {
        "commit": commit, "python": sys.version.split()[0],
        "platform": platform.platform(), "endpoint": API,
        "pages_requested": pages, "page_size": PAGE, "delay_s": DELAY_S,
        "sort": "downloads desc",
        "collected_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "caveats": [
            "public read-only metadata; no weights fetched",
            "head of the download distribution, not a uniform sample",
            "undeclared fraction is an upper bound on omission",
            "tag-based derivative detection is a lower bound and is incomplete",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("../out/tables"))
    ap.add_argument("--results", type=Path, default=Path("../eval/results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)

    print(f"collecting up to {args.pages * PAGE:,} models from public metadata...")
    snaps = collect(args.pages)
    if not snaps:
        print("no data collected; is the network reachable?")
        return 1

    st = analyse(snaps)
    when = datetime.now(timezone.utc).strftime("%d %B %Y")

    (args.out / "lineage.tex").write_text(table(st, when))
    (args.out / "macros-lineage.tex").write_text(macros(st, when))
    (args.results / "lineage_snapshot.json").write_text(
        json.dumps({"provenance": provenance(args.pages),
                    "stats": asdict(st),
                    "snapshot": [asdict(s) for s in snaps]}, indent=2)
    )

    print(f"\n  models measured ................. {st.n:,}")
    print(f"  declare a parent ................ {st.declared:,} ({(1-st.undeclared_fraction)*100:.1f}%)")
    print(f"  declare none (upper bd omission)  {st.undeclared:,} ({st.undeclared_fraction*100:.1f}%)")
    print(f"  ... of those, self-identified as derivative (lower bound):")
    print(f"        adapter/LoRA tags ......... {st.adapter_like_undeclared:,}")
    print(f"        quantization tags ......... {st.quantized_like_undeclared:,}")
    print(f"        merge tags ................ {st.merge_like_undeclared:,}")
    print(f"  download share behind undeclared  {st.undeclared_download_share*100:.1f}%")
    print(f"\n  snapshot saved -- this is the crawl's day-one baseline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
