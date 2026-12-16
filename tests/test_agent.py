import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from solgraph.agent import MissingKey, ask, build_agent, default_model
from solgraph.tools import ALLOWED, build_tools

from .conftest import ALICE, BOB, MINT

WRITE_WORDS = ("trade", "transfer", "send", "stake", "deploy", "mint_", "swap", "lend", "burn",
               "buy", "sell", "launch", "create", "faucet", "airdrop", "sign")


def test_toolset_is_exactly_the_read_only_allowlist(box):
    names = {t.name for t in build_tools(box)}
    assert names == ALLOWED
    assert not [n for n in names for w in WRITE_WORDS if w in n]


def test_bad_address_is_explained_without_a_network_call(box):
    calls_before = box.rpc._id
    tool = {t.name: t for t in build_tools(box)}["wallet_balances"]
    out = json.loads(tool.invoke({"address": "not-a-wallet"}))
    assert "not a Solana address" in out["error"]
    assert box.rpc._id == calls_before


def test_tools_end_to_end(box):
    tools = {t.name: t for t in build_tools(box)}
    bal = json.loads(tools["wallet_balances"].invoke({"address": ALICE}))
    assert bal["sol"] == 1.1 and bal["tokens"][0]["mint"] == MINT
    hist = json.loads(tools["recent_transactions"].invoke({"address": BOB, "limit": 5}))
    assert hist["loaded_transactions"] == 2
    tools["recent_transactions"].invoke({"address": ALICE})
    trace = json.loads(tools["trace_token_origin"].invoke({"address": BOB, "mint": MINT}))
    assert len(trace["transfers"]) == 2
    assert {t["source_kind"] for t in trace["transfers"]} == {"user"}
    cps = json.loads(tools["wallet_counterparties"].invoke({"address": ALICE}))
    assert {c["kind"] for c in cps} == {"user"}
    assert json.loads(tools["check_wallet_changes"].invoke({"address": ALICE}))["first_snapshot"]
    assert json.loads(tools["check_wallet_changes"].invoke({"address": ALICE}))["changes"] == []
    assert json.loads(tools["token_info"].invoke({"query": "USDC"}))["price_usd"] == 1.0
    assert json.loads(tools["graph_stats"].invoke({}))["transfers"] == 4


def test_limits_are_enforced(box):
    tool = {t.name: t for t in build_tools(box)}["recent_transactions"]
    assert "Invalid input" in tool.invoke({"address": ALICE, "limit": 500})


class ToolCallingFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):
        return self


def test_agent_calls_a_tool_and_answers(box):
    model = ToolCallingFake(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "wallet_balances", "args": {"address": ALICE},
                                           "id": "c1", "type": "tool_call"}]),
        AIMessage(content="That wallet holds 1.1 SOL and 75 USDC."),
    ]))
    agent = build_agent(model, box, "devnet")
    assert ask(agent, "what does this wallet hold?") == "That wallet holds 1.1 SOL and 75 USDC."
    assert box.graph.holdings(ALICE)["SOL"] == 1.1


def test_model_is_picked_from_the_key(monkeypatch):
    from solgraph.config import Settings

    for k in ("SOLGRAPH_MODEL", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    assert Settings.load().model.startswith("gemini")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "y")
    assert Settings.load().model.startswith("claude")
    monkeypatch.setenv("SOLGRAPH_MODEL", "gemini-2.5-pro")
    assert Settings.load().model == "gemini-2.5-pro"


def test_gemini_model_builds(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    assert type(default_model("gemini-3.5-flash")).__name__ == "ChatGoogleGenerativeAI"


KEYS = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY")


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "gemini-3.5-flash"])
def test_no_key_is_a_message_not_a_traceback(monkeypatch, model):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(MissingKey, match="GOOGLE_API_KEY .* or ANTHROPIC_API_KEY"):
        default_model(model)


@pytest.mark.parametrize("cmd", [["ask", "what is rent?"], ["chat"]])
def test_cli_without_a_key_exits_cleanly(monkeypatch, capsys, tmp_path, cmd):
    from solgraph.__main__ import main

    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.setenv("SOLGRAPH_CACHE", "off")
    for k in (*KEYS, "SOLGRAPH_MODEL", "SOLGRAPH_PG_DSN"):
        monkeypatch.delenv(k, raising=False)
    assert main(cmd) == 1
    out = capsys.readouterr()
    assert "error: The AI guide needs a key" in out.err and "SolGraph chat" not in out.out


@pytest.fixture
def fake_claude(monkeypatch):
    """A local server that answers like the Messages API and records what it was sent."""
    sent = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            sent.append(body)
            reply = json.dumps({
                "id": "m1", "type": "message", "role": "assistant", "model": body["model"],
                "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                            {"type": "text", "text": "Rent is a deposit."}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    yield sent
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-opus-5-5"])
def test_claude_gets_a_request_it_accepts(fake_claude, box, model):
    """Current Claude models reject sampling settings, which made every `ask` fail."""
    agent = build_agent(default_model(model), box, "devnet")
    assert ask(agent, "what is rent?") == "Rent is a deposit."
    (body,) = fake_claude
    assert body["model"] == model and not {"temperature", "top_p", "top_k"} & set(body)
    assert {t["name"] for t in body["tools"]} == ALLOWED


def test_an_empty_answer_says_why(box):
    model = ToolCallingFake(messages=iter([
        AIMessage(content=[], response_metadata={"stop_reason": "refusal"})]))
    assert "no answer (refusal)" in ask(build_agent(model, box, "devnet"), "hello there")
