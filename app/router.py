"""Decide, per message, whether to answer directly, search the knowledge base,
or search the web.

Two modes. Mode A uses the model's tool-use API. Mode B asks the model for a
small JSON object. B runs when the model has no tool support, or when A comes
back with something that cannot be used.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .errors import RouterError, ToolsUnsupported

ROUTES = ("direct", "kb", "web")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search the organisation's own documents: policies, handbooks, checklists, "
                "runbooks and internal how-to guides. Use for any question about how this "
                "organisation does something."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look for"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Search the public internet. Use for anything that changes over time or is about "
                "the outside world: news, prices, weather, opening hours, other companies, "
                "product releases, current versions."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "A web search query"}},
                "required": ["query"],
            },
        },
    },
]

_TOOL_TO_ROUTE = {"search_knowledge_base": "kb", "search_web": "web"}

ROUTING_RULES = """How to choose:
- Greetings, small talk, questions about you, and tasks you can do with only the text in the
  message (rewrite, summarise, translate, draft, calculate, explain a general concept):
  answer directly. Do not call a tool.
- Questions about this organisation's own rules, policies, procedures or internal guides,
  including what staff should do when something goes wrong at work (an outage, a fault,
  an incident): call search_knowledge_base.
- Questions that need current or outside-world facts (news, prices, weather, other companies,
  latest versions, opening hours): call search_web."""

CLASSIFIER_PROMPT = """You are a routing classifier. Reply with one JSON object and nothing else:
{"action": "direct" | "search_kb" | "search_web", "query": "<search query, or null for direct>"}

- "direct": greetings, small talk, questions about the assistant, and tasks that need only the
  text in the message (rewrite, summarise, translate, draft, calculate, explain a general concept).
- "search_kb": questions about this organisation's own rules, policies, procedures or internal guides,
  including what staff should do when something goes wrong at work (an outage, a fault, an incident).
- "search_web": questions that need current or outside-world facts (news, prices, weather,
  other companies, latest versions, opening hours)."""

_ACTION_TO_ROUTE = {"direct": "direct", "search_kb": "kb", "search_web": "web"}


@dataclass
class Decision:
    route: str            # "direct" | "kb" | "web"
    query: str | None     # search query for kb and web
    mode: str             # "tools" | "classifier"
    reply: str | None = None  # the model's answer, when route is "direct" and mode is "tools"


def _parse_classifier(text: str, message: str) -> Decision | None:
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    route = _ACTION_TO_ROUTE.get(str(data.get("action", "")).strip().lower())
    if route is None:
        return None
    query = data.get("query")
    if route == "direct":
        return Decision("direct", None, "classifier")
    return Decision(route, query.strip() if isinstance(query, str) and query.strip() else message, "classifier")


def classify(llm, message: str) -> Decision:
    """Mode B."""
    reply = llm.chat(
        [{"role": "system", "content": CLASSIFIER_PROMPT}, {"role": "user", "content": message}],
        json_mode=True,
    )
    decision = _parse_classifier(reply.content, message)
    if decision is None:
        raise RouterError(f"The classifier reply was not a routing decision: {reply.content[:120]!r}")
    return decision


def route(llm, message: str, system_prompt: str, history: list[dict] | None = None) -> Decision:
    """Mode A, falling back to mode B."""
    messages = [
        {"role": "system", "content": f"{system_prompt}\n\n{ROUTING_RULES}"},
        *(history or []),
        {"role": "user", "content": message},
    ]
    try:
        reply = llm.chat(messages, tools=TOOLS)
    except ToolsUnsupported:
        return classify(llm, message)

    if reply.tool_calls:
        call = reply.tool_calls[0]
        chosen = _TOOL_TO_ROUTE.get(call.name)
        if chosen is None:  # the model invented a tool
            return classify(llm, message)
        query = call.arguments.get("query")
        return Decision(chosen, query.strip() if isinstance(query, str) and query.strip() else message, "tools")

    text = reply.content.strip()
    if not text:
        return classify(llm, message)
    if text.startswith("{"):
        # Some models write the tool call as text. Read it as a decision if it is one.
        as_tool = _parse_text_tool_call(text, message)
        if as_tool is not None:
            return as_tool
    return Decision("direct", None, "tools", reply=text)


def _parse_text_tool_call(text: str, message: str) -> Decision | None:
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    chosen = _TOOL_TO_ROUTE.get(str(data.get("name", "")))
    if chosen is None:
        return _parse_classifier(text, message)
    args = data.get("arguments") or data.get("parameters") or {}
    query = args.get("query") if isinstance(args, dict) else None
    return Decision(chosen, query.strip() if isinstance(query, str) and query.strip() else message, "tools")
