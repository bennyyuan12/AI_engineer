import os

import instructor
import nest_asyncio2
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langsmith import Client, get_current_run_tree, traceable
from openai import OpenAI
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

nest_asyncio2.apply()

from ragas import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

from api.agents.agents import RAGUsedContext
from api.agents.tools import process_context, retrieve_similar_books
from api.agents.utils.prompt_management import prompt_template_config


class RAGGenerationResponse(BaseModel):
    answer: str = Field(description="The answer to the question")
    references: list[RAGUsedContext] = Field(description="List of items used to answer the question")


@traceable(name="create_prompt", run_type="prompt")
def build_prompt(preprocessed_context, user_query):
    template = prompt_template_config("retrieval_generation.yaml", "retrieval_generation")
    return template.render(preprocessed_context=preprocessed_context, user_query=user_query)


@traceable(
    name="generate_answer",
    run_type="llm",
    metadata={"ls_provider": "openai", "ls_model": "gpt-4.1-mini"},
)
def generate_answer(prompt):
    client = instructor.from_openai(OpenAI())
    response, raw_response = client.chat.completions.create_with_completion(
        model="gpt-4.1-mini",
        messages=[{"role": "system", "content": prompt}],
        temperature=0,
        response_model=RAGGenerationResponse,
    )
    current_run = get_current_run_tree()
    if current_run:
        current_run.metadata["usage_metadata"] = {
            "input_tokens": raw_response.usage.prompt_tokens,
            "output_tokens": raw_response.usage.completion_tokens,
            "total_tokens": raw_response.usage.total_tokens,
            "llm_model": "gpt-4.1-mini",
        }
    return response


@traceable(name="rag_pipeline")
def rag_pipeline(question, top_k=5):
    qdrant_client = QdrantClient(url=os.environ.get("QDRANT_URL", "http://localhost:6333"))
    retrieved_context = retrieve_similar_books(question, qdrant_client, top_k)
    processed_context = process_context(retrieved_context)
    prompt = build_prompt(processed_context, question)
    answer = generate_answer(prompt)
    return {
        "answer": answer.answer,
        "references": answer.references,
        "question": question,
        "retrieved_context": retrieved_context,
        "retrieved_context_ids": retrieved_context["context_ids"],
        "similarity_scores": retrieved_context["similarity_scores"],
    }


def predict(inputs: dict) -> dict:
    return rag_pipeline(inputs["question"])


def evaluate_ragas(inputs: dict, outputs: dict, reference_outputs: dict) -> list[dict]:
    retrieved = outputs["retrieved_context"]
    sample = SingleTurnSample(
        user_input=inputs["question"],
        response=outputs["answer"],
        retrieved_contexts=[
            f"ID: {book_id}, Rating: {rating}, Description: {description}"
            for book_id, rating, description in zip(
                retrieved["context_ids"], retrieved["ratings"], retrieved["context"]
            )
        ],
        reference=reference_outputs["ground_truth"],
    )

    # Each example gets its own judge because Ragas changes the model's settings.
    judge = LangchainLLMWrapper(ChatOpenAI(model="gpt-4.1-mini", temperature=0))
    embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model="text-embedding-3-small")
    )
    metrics = [
        LLMContextRecall(llm=judge),
        LLMContextPrecisionWithReference(name="context_precision", llm=judge),
        Faithfulness(llm=judge),
        ResponseRelevancy(
            name="response_relevancy", llm=judge, embeddings=embeddings
        ),
    ]

    return [
        {"key": metric.name, "score": metric.single_turn_score(sample)}
        for metric in metrics
    ]


def main():
    return Client().evaluate(
        predict,
        data="rag-evaluation-dataset",
        evaluators=[evaluate_ragas],
        experiment_prefix="retriever",
        max_concurrency=10,
    ) # type: ignore


if __name__ == "__main__":
    main()
