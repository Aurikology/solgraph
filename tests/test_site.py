"""The project page: the snapshot is devnet-only and complete, and the build still fits the app's page."""
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP = json.loads((ROOT / "docs" / "site" / "snapshot.json").read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "build_site.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def test_snapshot_answers_every_call_the_page_makes():
    for w in SNAP["wallets"]:
        want = [f"POST /wallet/{w}/ingest?limit=15", f"GET /wallet/{w}/balances", f"GET /wallet/{w}/counterparties",
                *(f"GET /wallet/{w}/graph?depth={d}" for d in (1, 2, 3))]
        assert all(k in SNAP["responses"] for k in want)
    assert len(SNAP["responses"]) == 6 * len(SNAP["wallets"])
    assert "kraken" not in json.dumps(SNAP).lower()


def test_explorer_is_the_apps_page_on_the_snapshot():
    page = build.explorer((ROOT / "solgraph" / "static" / "index.html").read_text(encoding="utf-8"))
    assert page.index("const snapshot") < page.index("async function api")
    assert "/ingest?limit=15`" in page  # the recorded limit is the one the page asks for


def test_page_numbers_come_from_the_readme():
    rows = build.retrieval((ROOT / "README.md").read_text(encoding="utf-8"))
    best, hybrid = rows[0], next(r for r in rows if "equal weights" in r["mode"])
    page = (ROOT / "docs" / "site" / "index.html").read_text(encoding="utf-8")
    quoted = re.search(r"from (\d+)% to (\d+)%", page)
    assert (int(quoted[1]), int(quoted[2])) == (round(hybrid["hit1"] * 100), round(best["hit1"] * 100))
