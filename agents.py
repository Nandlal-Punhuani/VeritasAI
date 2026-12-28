import os
import sys
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from prompts import (
    research_prompt,
    verification_prompt,
    analysis_prompt,
    report_prompt,
)


class ClaimState(TypedDict):
    claim: str
    messages: Annotated[list[Any], add_messages]
    research: str
    verification: str
    analysis: str
    report: str
    tool_rounds: int


def make_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it in Streamlit Cloud > App settings > Secrets."
        )

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        temperature=0,
        api_key=api_key,
    )


async def run_verification(claim: str) -> dict:
    """Run the four-agent claim verification workflow using Groq and MCP tools."""

    server_file = Path(__file__).with_name("mcp_server.py").resolve()

    client = MultiServerMCPClient({
        "veritas_tools": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(server_file)],
        }
    })

    tools = await client.get_tools()
    if not tools:
        raise RuntimeError("The MCP server did not provide any tools.")

    llm = make_llm()
    research_llm = llm.bind_tools(tools)

    async def research_agent(state: ClaimState):
        prompt_value = research_prompt.invoke({
            "messages": state["messages"]
        })
        response = await research_llm.ainvoke(prompt_value)
        return {
            "messages": [response],
            "tool_rounds": state.get("tool_rounds", 0) + 1,
        }

    def route_after_research(state: ClaimState):
        last_message = state["messages"][-1]
        has_tool_calls = bool(getattr(last_message, "tool_calls", None))
        # Limit research tool cycles to avoid long or endless runs.
        if has_tool_calls and state.get("tool_rounds", 0) <= 3:
            return "tools"
        return "collect"

    def collect_research(state: ClaimState):
        parts = []
        for message in state["messages"]:
            if isinstance(message, ToolMessage):
                parts.append(f"TOOL RESULT:\n{message.content}")
            elif getattr(message, "type", "") == "ai" and message.content:
                parts.append(f"RESEARCH AGENT:\n{message.content}")

        research_text = "\n\n".join(parts)
        if not research_text.strip():
            research_text = "The research agent did not return usable findings."
        return {"research": research_text}

    async def verification_agent(state: ClaimState):
        prompt_value = verification_prompt.invoke({
            "claim": state["claim"],
            "research": state["research"],
        })
        response = await llm.ainvoke(prompt_value)
        return {"verification": response.content}

    async def analysis_agent(state: ClaimState):
        prompt_value = analysis_prompt.invoke({
            "claim": state["claim"],
            "verification": state["verification"],
        })
        response = await llm.ainvoke(prompt_value)
        return {"analysis": response.content}

    async def report_agent(state: ClaimState):
        prompt_value = report_prompt.invoke({
            "claim": state["claim"],
            "research": state["research"],
            "verification": state["verification"],
            "analysis": state["analysis"],
        })
        response = await llm.ainvoke(prompt_value)
        return {"report": response.content}

    graph = StateGraph(ClaimState)
    graph.add_node("research", research_agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("collect", collect_research)
    graph.add_node("verification", verification_agent)
    graph.add_node("analysis", analysis_agent)
    graph.add_node("report", report_agent)

    graph.add_edge(START, "research")
    graph.add_conditional_edges(
        "research",
        route_after_research,
        {
            "tools": "tools",
            "collect": "collect",
        },
    )
    graph.add_edge("tools", "research")
    graph.add_edge("collect", "verification")
    graph.add_edge("verification", "analysis")
    graph.add_edge("analysis", "report")
    graph.add_edge("report", END)

    workflow = graph.compile()

    initial_state = {
        "claim": claim,
        "messages": [HumanMessage(content=claim)],
        "research": "",
        "verification": "",
        "analysis": "",
        "report": "",
        "tool_rounds": 0,
    }

    return await workflow.ainvoke(
        initial_state,
        config={"recursion_limit": 15},
    )
