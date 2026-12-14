import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient


with (
    patch.dict(os.environ, {
        "OPENAI_API_KEY": "test-openai-key",
        "ANTHROPIC_API_KEY": "test-anthropic-key",
        "GROK_API_KEY": "test-grok-key",
        "GOOGLE_API_KEY": "test-google-key",
    }),
    patch("instructor.from_openai") as wrap_openai,
    patch("openai.OpenAI") as openai,
    patch("qdrant_client.QdrantClient") as qdrant,
):
    from api.app import app
    openai.return_value.embeddings.create.assert_not_called()
    wrap_openai.assert_not_called()
    wrap_openai.return_value.chat.completions.create_with_completion.assert_not_called()
    qdrant.assert_not_called()


class RAGApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()

    @patch("api.api.endpoints.rag_pipeline_wrapper")
    def test_health_and_docs_do_not_call_the_model(self, pipeline):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        for path in ("/docs", "/openapi.json"):
            self.assertEqual(self.client.get(path).status_code, 200)
        pipeline.assert_not_called()

    @patch(
        "api.api.endpoints.rag_pipeline_wrapper",
        return_value={
            "answer": "A science fiction recommendation",
            "used_context": [{
                "image_url": "https://example.com/book-1.jpg",
                "price": 12.5,
                "description": "A science fiction novel",
            }],
        },
    )
    def test_rag_contract(self, pipeline):
        response = self.client.post(
            "/rag/", json={"query": "science fiction", "thread_id": "test-thread"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "request_id": response.headers["X-Request-ID"],
            **pipeline.return_value,
        })
        self.assertTrue(response.headers["X-Request-ID"])
        pipeline.assert_called_once_with("science fiction", "test-thread")

    @patch("api.api.endpoints.rag_pipeline_wrapper")
    def test_invalid_query_is_rejected_before_the_model(self, pipeline):
        response = self.client.post(
            "/rag/", json={"wrong_field": "science fiction", "thread_id": "test-thread"}
        )
        self.assertEqual(response.status_code, 422)
        pipeline.assert_not_called()


if __name__ == "__main__":
    unittest.main()
