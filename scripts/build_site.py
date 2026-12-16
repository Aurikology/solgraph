#!/usr/bin/env python3
"""Builds the project page into OUT_DIR (default _site). Standard library only.

  index.html           docs/site/index.html, with the retrieval table from the README filled in
  explorer/index.html  the app's own graph page, answering from docs/site/snapshot.json

usage: python scripts/build_site.py [OUT_DIR]
"""
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "docs" / "site"

SHIM = """<script>
// Project page only: there is no server here, so the API's answers come from a recorded snapshot.
const snapshot = fetch("../snapshot.json").then((r) => r.json());
window.fetch = async (path, opts) => {
  const s = await snapshot;
  if (path === "/health") return Response.json({ network: `devnet snapshot ${s.takenAt}`, graph: "" });
  const hit = s.responses[`${opts?.method ?? "GET"} ${path}`];
  return hit ? Response.json(hit) : Response.json({ detail:
    `This demo has ${s.wallets.length} recorded wallets, and this isn't one of them. Run SolGraph yourself to load any wallet.` },
    { status: 404 });
};
</script>
"""


def retrieval(readme):
    """The first results table under 'Measured retrieval quality': [{mode, hit1, recall5, default}]."""
    part = readme.split("### Measured retrieval quality", 1)[1].split("\n| Mode |", 1)[1]
    rows = []
    for line in part.splitlines()[2:]:
        if not line.startswith("|"):
            break
        c = [x.strip().replace("*", "") for x in line.strip("|").split("|")]
        rows.append({"mode": c[0], "hit1": float(c[1]), "recall5": float(c[2]), "default": "the default since" in c[0]})
    assert len(rows) == 5 and sum(r["default"] for r in rows) == 1, rows
    assert max(rows, key=lambda r: r["hit1"])["default"], "the page says the default is the best one"
    return rows


def explorer(page):
    """The app's page with its API calls answered by the snapshot."""
    assert page.count("\n<script>\n") == 1
    page = page.replace("\n<script>\n", "\n" + SHIM + "<script>\n")
    # One hop reads best at this size, and on a phone the graph goes above the panel.
    for old, new in (('<option value="1">', '<option value="1" selected>'), ('<option value="2" selected>', '<option value="2">'),
                     ("</style>", "  @media (max-width: 760px) { .canvas { order: -1; height: 420px; } }\n</style>")):
        assert page.count(old) == 1, old
        page = page.replace(old, new)
    # The pill and the explorer links read the network name; the snapshot's label is not one.
    old = "network = h.network;"
    assert page.count(old) == 1
    page = page.replace(old, 'network = "devnet";')
    pill = '$("net").textContent = `${h.network} · ${h.graph === "AgeGraph" ? "Apache AGE" : "in-memory graph"}`;'
    assert page.count(pill) == 1
    return page.replace(pill, '$("net").textContent = h.network;')


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "_site"
    (out / "explorer").mkdir(parents=True, exist_ok=True)
    snap = json.loads((SITE / "snapshot.json").read_text(encoding="utf-8"))
    page = (SITE / "index.html").read_text(encoding="utf-8")
    assert page.count("__DATA__") == 1
    data = {"rows": retrieval((ROOT / "README.md").read_text(encoding="utf-8")), "takenAt": snap["takenAt"],
            "wallets": snap["wallets"]}
    (out / "index.html").write_text(page.replace("__DATA__", json.dumps(data)), encoding="utf-8", newline="\n")
    html = (ROOT / "solgraph" / "static" / "index.html").read_text(encoding="utf-8")
    (out / "explorer" / "index.html").write_text(explorer(html), encoding="utf-8", newline="\n")
    shutil.copy(SITE / "snapshot.json", out / "snapshot.json")
    print(f"{out}: {len(snap['wallets'])} wallets, snapshot of {snap['takenAt']}")


if __name__ == "__main__":
    main()
