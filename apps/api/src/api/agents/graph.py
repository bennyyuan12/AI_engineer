import os

import numpy as np
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from api.agents.agents import State, agent_node, intent_router_node
from api.agents.tools import get_formatted_context
from api.agents.utils.utils import get_tool_descriptions
from api.core.config import config


def intent_router_conditional_edges(state: State) -> str:
    if state.question_relevancy:
        return "agent_node"
    return "end"


def tool_router(state: State) -> str:
    if state.final_answer or state.iteration > 2:
        return "end"
    if state.tool_calls:
        return "tools"
    return "end"


workflow = StateGraph(State)
tools = [get_formatted_context]
tool_description = get_tool_descriptions(tools)

workflow.add_node("intent_router_node", intent_router_node)
workflow.add_node("agent_node", agent_node)
workflow.add_node("tool_node", ToolNode(tools))
workflow.add_edge(START, "intent_router_node")
workflow.add_conditional_edges(
    "intent_router_node",
    intent_router_conditional_edges,
    {"agent_node": "agent_node", "end": END},
)
workflow.add_conditional_edges(
    "agent_node", tool_router, {"tools": "tool_node", "end": END}
)
workflow.add_edge("tool_node", "agent_node")


def rag_pipeline_wrapper(question: str, thread_id: str):
    with PostgresSaver.from_conn_string(config.POSTGRES_URL) as checkpointer:
        graph = workflow.compile(checkpointer=checkpointer)
        result = graph.invoke(
            {
                "messages": [{"role": "user", "content": question}],
                "available_tools": tool_description,
            },
            config={"configurable": {"thread_id": thread_id}},
        )

    used_context = []
    if result["references"]:
        qdrant_client = QdrantClient(
            url=os.environ.get("QDRANT_URL", "http://localhost:6333")
        )
        dummy_vector = np.zeros(1536).tolist()
        for item in result["references"]:
            points = qdrant_client.query_points(
                collection_name="Amazon-item-collection-01-hybrid-search",
                query=dummy_vector,
                using="text-embedding-3-small",
                limit=1,
                with_payload=True,
                query_filter=Filter(
                    must=[
                        FieldCondition(
                            key="parent_asin", match=MatchValue(value=item.id)
                        )
                    ]
                ),
            ).points
            for point in points:
                payload = point.payload
                if payload.get("image_url"):
                    used_context.append(
                        {
                            "image_url": payload["image_url"],
                            "price": payload.get("price"),
                            "description": item.description,
                        }
                    )
    return {"answer": result["answer"], "used_context": used_context}
