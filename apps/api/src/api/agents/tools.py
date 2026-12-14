import os

from dotenv import load_dotenv
from langsmith import get_current_run_tree, traceable
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Document, FusionQuery, Prefetch

load_dotenv()


@traceable(
    name="embed_query",
    run_type="embedding",
    metadata={"ls_provider": "openai", "ls_model": "text-embedding-3-small"},
)
def get_embedding(text, model="text-embedding-3-small"):
    response = OpenAI().embeddings.create(input=text, model=model)
    current_run = get_current_run_tree()
    if current_run:
        current_run.metadata["usage_metadata"] = {
            "input_tokens": response.usage.prompt_tokens,
            "total_tokens": response.usage.total_tokens,
            "embedding_model": model,
        }
    return response.data[0].embedding


@traceable(name="retrieve_similar_books", run_type="retriever")
def retrieve_similar_books(query, qdrant_client, top_k=5):
    query_embedding = get_embedding(query)
    search_result = qdrant_client.query_points(
        collection_name="Amazon-item-collection-01-hybrid-search",
        prefetch=[
            Prefetch(query=query_embedding, using="text-embedding-3-small", limit=20),
            Prefetch(
                query=Document(text=query, model="qdrant/bm25"), using="bm25", limit=20
            ),
        ],
        query=FusionQuery(fusion="rrf"),
        limit=top_k,
    )

    retrieved_context_ids = []
    retrieved_context = []
    similarity_scores = []
    retrieved_context_ratings = []

    for result in search_result.points:
        retrieved_context_ids.append(result.payload["parent_asin"])
        retrieved_context.append(result.payload["description"])
        similarity_scores.append(result.score)
        retrieved_context_ratings.append(result.payload["average_rating"])

    return {
        "context_ids": retrieved_context_ids,
        "context": retrieved_context,
        "similarity_scores": similarity_scores,
        "ratings": retrieved_context_ratings,
    }


@traceable(name="format_retrieved_context", run_type="prompt")
def process_context(retrieved_context):
    formatted_context = ""
    for book_id, chunk, rating in zip(
        retrieved_context["context_ids"],
        retrieved_context["context"],
        retrieved_context["ratings"],
    ):
        formatted_context += (
            f"- ID: {book_id}, Rating: {rating}, Description: {chunk}\n\n"
        )
    return formatted_context


def get_formatted_context(query: str, top_k: int = 5) -> str:
    """Get the top k books from the catalog for a given query.

    Args:
        query: The query to search the catalog for.
        top_k: The number of books to retrieve.

    Returns:
        A string containing the ID, rating, and description of each book.
    """
    qdrant_client = QdrantClient(
        url=os.environ.get("QDRANT_URL", "http://localhost:6333")
    )
    retrieved_context = retrieve_similar_books(query, qdrant_client, top_k)
    return process_context(retrieved_context)
