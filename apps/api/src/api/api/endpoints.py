from fastapi import APIRouter, Request

from api.agents.graph import rag_pipeline_wrapper
from api.api.models import RAGRequest, RAGResponse, RAGUsedContext


rag_router = APIRouter()


@rag_router.post("/")
def rag(request: Request, payload: RAGRequest) -> RAGResponse:
    answer = rag_pipeline_wrapper(payload.query, payload.thread_id)
    return RAGResponse(
        request_id=request.state.request_id,
        answer=answer["answer"],
        used_context=[RAGUsedContext(**item) for item in answer["used_context"]],
    )


api_router = APIRouter()
api_router.include_router(rag_router, prefix="/rag")
