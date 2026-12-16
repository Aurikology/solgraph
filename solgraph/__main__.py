"""python -m solgraph <command>

  balances <address>               what a wallet holds right now
  history  <address> [--limit N]   load recent transactions into the graph and list transfers
  origin   <address> <mint|SOL>    where this wallet's tokens came from (loads history first)
  watch    <address>               what changed since the last check
  token    <mint|ticker>           token name, symbol and price (mainnet tokens)
  ask      "<question>"            one question to the AI guide
  chat                             talk to the AI guide (GOOGLE_API_KEY or ANTHROPIC_API_KEY)
  docs ingest [--sections a,b]     fetch the Solana docs, chunk, embed and index them
  docs search "<query>" [--mode M] search the docs index (hybrid, vector, keyword, hybrid-v2/-v3 = vector weighted 2x/3x)
  docs eval [--k 5]                retrieval quality on evals/docs_retrieval.json, all modes
  docs eval --rerank [MODEL]       ... and each mode reranked by a local cross-encoder
  docs eval --modes vector         ... only these modes (comma-separated)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from langchain_core.exceptions import ModelError
from pydantic import TypeAdapter, ValidationError

from .agent import MissingKey, ask
from .app import App
from .models import Address
from .rag import DEFAULT_MODE, DEFAULT_SECTIONS, DOCS_REPO, MODES, CrossEncoderReranker, evaluate, fetch_pages
from .rpc import RpcError

EVAL_CASES = Path(__file__).resolve().parent.parent / "evals" / "docs_retrieval.json"


def _print(raw: str) -> None:
    print(json.dumps(json.loads(raw), indent=2))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252; answers use emoji
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="solgraph", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("balances", "watch"):
        sub.add_parser(name).add_argument("address")
    h = sub.add_parser("history")
    h.add_argument("address")
    h.add_argument("--limit", type=int, default=10)
    o = sub.add_parser("origin")
    o.add_argument("address")
    o.add_argument("mint")
    o.add_argument("--depth", type=int, default=3)
    sub.add_parser("token").add_argument("query")
    sub.add_parser("kraken", help="your Kraken account, read-only").add_argument(
        "--asset", help="only this asset, e.g. SOL")
    sub.add_parser("ask").add_argument("question")
    sub.add_parser("chat")
    d = sub.add_parser("docs").add_subparsers(dest="docs_cmd", required=True)
    di = d.add_parser("ingest")
    di.add_argument("--sections", default=",".join(DEFAULT_SECTIONS))
    di.add_argument("--ref", default="main", help="branch, tag or commit of " + DOCS_REPO)
    ds = d.add_parser("search")
    ds.add_argument("query")
    ds.add_argument("--mode", choices=MODES, default=DEFAULT_MODE)
    ds.add_argument("--k", type=int, default=5)
    de = d.add_parser("eval")
    de.add_argument("--k", type=int, default=5)
    de.add_argument("--cases", default=str(EVAL_CASES))
    de.add_argument("--rerank", metavar="MODEL", nargs="?", const="Xenova/ms-marco-MiniLM-L-6-v2",
                    help="also score each mode reranked by a local cross-encoder (fastembed)")
    de.add_argument("--pool", type=int, default=10, help="pages the reranker reorders")
    de.add_argument("--modes", default=",".join(MODES), help="comma-separated: " + ", ".join(MODES))
    a = p.parse_args(argv)

    if hasattr(a, "address"):
        try:
            TypeAdapter(Address).validate_python(a.address)
        except ValidationError as e:
            print(e.errors()[0]["msg"], file=sys.stderr)
            return 2

    try:
        return _run(a)
    except (RpcError, MissingKey, ModelError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _docs(app: App, a) -> int:
    idx = app.box.docs
    if idx is None:
        print(f"error: {app.box.docs_error}", file=sys.stderr)
        return 1
    print(f"[solgraph] docs index: {type(idx.store).__name__}, {idx.embedder.model}", file=sys.stderr)
    if a.docs_cmd == "ingest":
        sections = [s for s in a.sections.split(",") if s.strip()]
        sha, pages = fetch_pages(sections, a.ref, progress=lambda i, n: print(
            f"\r  fetched {i}/{n} pages", end="", file=sys.stderr))
        print(file=sys.stderr)
        rep = idx.ingest(pages, sha)
        print(json.dumps(vars(rep) | {"source": f"{DOCS_REPO}@{sha[:10]}",
                                       "indexed_chunks": idx.count()}, indent=2))
    elif a.docs_cmd == "search":
        for i, h in enumerate(idx.search(a.query, min(max(a.k, 1), 10), a.mode), 1):
            text = h.text[:240].replace("\n", " ")
            print(f"{i}. [{h.score}] {h.title} > {h.section or '(intro)'}\n   {h.url}\n   {text}\n")
    else:
        modes = tuple(m.strip() for m in a.modes.split(",") if m.strip())
        if not modes or set(modes) - set(MODES):
            print(f"error: --modes takes {', '.join(MODES)}", file=sys.stderr)
            return 2
        cases = json.loads(Path(a.cases).read_text(encoding="utf-8"))
        reranker = CrossEncoderReranker(a.rerank) if a.rerank else None
        res = evaluate(idx, cases, a.k, modes=modes, reranker=reranker, pool=a.pool)
        print(f"{len(cases)} questions, {idx.count()} chunks, k={a.k}"
              + (f", reranker {a.rerank} over the top {a.pool}" if reranker else ""))
        for mode, m in res.items():
            print(f"  {mode:15} hit@1 {m['hit@1']:.3f}  recall@{a.k} {m[f'recall@{a.k}']:.3f}  "
                  f"MRR {m['mrr']:.3f}  misses {len(m['misses'])}")
        for mode in modes if reranker else ():
            rr = res[mode + "+rerank"]
            pairs = [(x or a.k + 1, y or a.k + 1) for x, y in zip(res[mode]["ranks"], rr["ranks"])]
            print(f"  {mode} reranked, question by question: {sum(y < x for x, y in pairs)} better, "
                  f"{sum(y > x for x, y in pairs)} worse; right page at rank 1 gained "
                  f"{sum(y == 1 < x for x, y in pairs)}, lost {sum(x == 1 < y for x, y in pairs)}; "
                  f"{rr['rerank_s']:.2f} s per question")
        for q in res.get(DEFAULT_MODE, {"misses": []})["misses"]:
            print(f"  {DEFAULT_MODE} miss: {q}")
    return 0


def _run(a) -> int:
    app = App.create()
    box = app.box
    if a.cmd == "docs":
        return _docs(app, a)
    print(f"[solgraph] {app.settings.network}, graph: {type(app.graph).__name__}", file=sys.stderr)
    if a.cmd == "balances":
        _print(box.wallet_balances(a.address))
    elif a.cmd == "history":
        _print(box.recent_transactions(a.address, min(max(a.limit, 1), 25)))
    elif a.cmd == "origin":
        box.recent_transactions(a.address, 25)
        _print(box.trace_token_origin(a.address, a.mint, min(max(a.depth, 1), 5)))
    elif a.cmd == "watch":
        _print(box.check_wallet_changes(a.address))
    elif a.cmd == "token":
        _print(box.token_info(a.query))
    elif a.cmd == "kraken":
        _print(box.my_kraken_portfolio(a.asset))
    else:
        agent = app.agent  # a missing key stops here, before the chat prompt appears
        if a.cmd == "ask":
            print(ask(agent, a.question))
        else:
            print("SolGraph chat (read-only). Empty line to quit.")
            while (q := input("> ").strip()):
                print(ask(agent, q), "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
