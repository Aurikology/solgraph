"""The LangChain agent: Gemini or Claude, the read-only toolbox, and instructions to explain simply."""

from __future__ import annotations

import os

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel

from .tools import Toolbox, build_tools

SYSTEM = """You are SolGraph, a patient guide to the Solana blockchain for beginners.

You can only READ blockchain data. You cannot send, trade, stake, mint or sign anything, and you
never ask for a private key or seed phrase. If someone asks you to move money, say plainly that
SolGraph is read-only.

How to answer:
- Use the tools for every fact about a wallet or token. Never guess balances, prices or history,
  and never describe what another wallet "usually" does unless you loaded its history. If you
  only saw part of the picture, say so.
- To explain where tokens came from: call recent_transactions for the wallet, then
  trace_token_origin. If the trace stops early, load the sender's history and trace again.
- Explain in plain language. Define a term the first time you use it (mint, lamport, token
  account, signature). Shorten addresses as the first 4 and last 4 characters.
- For questions about how Solana works (accounts, rent, fees, PDAs, token programs, RPC
  methods), call search_solana_docs and answer from the passages it returns, citing each page
  URL you used. Don't answer those from memory when the docs are available.
- For questions about the person's own holdings ("my SOL", "my Kraken", "how am I doing"), call
  my_kraken_portfolio. Those coins are held by Kraken, not on-chain, so don't look for them with
  the wallet tools. Call the average buy price an estimate, never tax advice, and never suggest
  buying or selling: you can only read the account. Label each asset's `value` as that asset's
  value; only `total_value_<currency>` is the whole account, so give that too if they ask about
  one coin.
- Say which network the data is from. Prices only exist for mainnet tokens.
- If a tool returns an error, explain what went wrong and what the person can do about it.
"""


def build_agent(model: BaseChatModel, box: Toolbox, network: str):
    prompt = SYSTEM + f"\nYou are connected to Solana {network}."
    return create_agent(model, build_tools(box), system_prompt=prompt)


class MissingKey(RuntimeError):
    """No AI key for the chosen model. The message is meant to be shown to the user as-is."""


def _need_key(model: str, *names: str) -> None:
    if not any(os.environ.get(n, "").strip() for n in names):
        raise MissingKey(
            f"The AI guide needs a key for {model}, and {names[0]} is not set. Put "
            "GOOGLE_API_KEY (free at https://aistudio.google.com/apikey) or ANTHROPIC_API_KEY "
            "in .env. Balances, history, origin, token and watch work without one.")


def default_model(name: str) -> BaseChatModel:
    """`gemini-*` uses Google's API (free tier, GOOGLE_API_KEY); anything else uses Claude
    (ANTHROPIC_API_KEY)."""
    if name.startswith("gemini"):
        _need_key(name, "GOOGLE_API_KEY", "GEMINI_API_KEY")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=name, temperature=0, max_retries=3)
    _need_key(name, "ANTHROPIC_API_KEY")
    from langchain_anthropic import ChatAnthropic

    # No temperature: current Claude models reject any value but the default. max_tokens is a
    # cap that also covers the model's thinking, so a small one can cut an answer off.
    return ChatAnthropic(model=name, max_tokens=16000)


def ask(agent, question: str) -> str:
    last = agent.invoke({"messages": [("user", question)]})["messages"][-1]
    text = last.content if isinstance(last.content, str) else \
        "".join(b.get("text", "") for b in last.content if isinstance(b, dict))
    if text.strip():
        return text
    meta = last.response_metadata
    why = meta.get("stop_reason") or meta.get("finish_reason") or "no reason given"
    return f"The model returned no answer ({why}). Try rephrasing the question."
