import ast
import threading
import types
import unittest
from pathlib import Path


class QueryEmptyCollectionTest(unittest.TestCase):
    def test_query_returns_empty_result_without_searching(self):
        source_path = Path(__file__).parents[1] / "app.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        query_node = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "query"
        )
        namespace = {}
        exec(compile(ast.Module(body=[query_node], type_ignores=[]), source_path, "exec"), namespace)

        service = types.SimpleNamespace(
            lock=threading.Lock(),
            documents=[],
            tokenized_documents=[],
            bm25=None,
            ensure_ready=lambda: None,
        )

        def unexpected_search(*args, **kwargs):
            raise AssertionError("empty collections must not invoke retrieval")

        namespace["bm25_search"] = unexpected_search
        namespace["vector_search"] = unexpected_search
        namespace["rrf_fusion"] = unexpected_search

        result = namespace["query"](service, "synthetic question")

        self.assertEqual(
            result,
            {
                "question": "synthetic question",
                "answer": None,
                "sources": [],
                "message": "知识库为空，请先上传文档",
            },
        )


if __name__ == "__main__":
    unittest.main()
