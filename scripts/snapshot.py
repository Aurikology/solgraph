#!/usr/bin/env python3
"""Records the app's real answers for a few devnet wallets, so the graph page can run without a server.

Starts from one wallet, then follows its user-wallet counterparties. Writes docs/site/snapshot.json:
{"takenAt", "start", "wallets", "responses": {"GET /wallet/.../graph?depth=2": ...}}

usage: python scripts/snapshot.py WALLET [--wallets 4]      (devnet only, reads only)
"""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

# Fixed here so a local .env can't change what is recorded: devnet, in-memory graph, no keys.
os.environ.update(SOLGRAPH_NETWORK="devnet", SOLGRAPH_CACHE="off", SOLGRAPH_PG_DSN="", SOLGRAPH_REDIS_URL="",
                  SOLGRAPH_RPC_URL="https://api.devnet.solana.com", GOOGLE_API_KEY="", ANTHROPIC_API_KEY="",
                  KRAKEN_API_KEY="", KRAKEN_API_SECRET="")

from fastapi.testclient import TestClient  # noqa: E402

from solgraph.api import app  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "site" / "snapshot.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wallet")
    ap.add_argument("--wallets", type=int, default=4)
    args = ap.parse_args()
    http, responses = TestClient(app), {}

    def record(method, path):
        r = http.request(method, path)
        r.raise_for_status()
        responses[f"{method} {path}"] = r.json()
        return r.json()

    todo, done = [args.wallet], []
    while todo and len(done) < args.wallets:
        w = todo.pop(0)
        got = record("POST", f"/wallet/{w}/ingest?limit=15")
        done.append(w)
        print(w, got["loaded_transactions"], "transactions", got.get("could_not_load", 0), "failed")
        g = http.get(f"/wallet/{w}/graph?depth=1").json()
        todo += [n["id"] for n in g["nodes"] if n["kind"] == "user" and n["id"] not in done + todo]
    for w in done:  # after every wallet is loaded, so the drawings agree with each other
        for depth in (1, 2, 3):
            g = record("GET", f"/wallet/{w}/graph?depth={depth}")
        print(w, len(g["nodes"]), "addresses", len(g["edges"]), "transfers")
        record("GET", f"/wallet/{w}/balances")
        record("GET", f"/wallet/{w}/counterparties")
    health = http.get("/health").json()
    assert health["network"] == "devnet" and health["kraken"] is False
    data = {"takenAt": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "start": args.wallet, "wallets": done,
            "responses": responses}
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
