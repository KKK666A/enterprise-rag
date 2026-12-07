import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1]


class _Response:
    status_code = 200
    output = {
        "embeddings": [
            {"index": 0, "embedding": [0.1, 0.2]},
        ]
    }


class EmbeddingVectorDimensionTest(unittest.TestCase):
    def test_encode_rejects_vector_with_unexpected_dimension(self):
        dashscope = types.ModuleType("dashscope")
        dashscope.MultiModalEmbedding = types.SimpleNamespace(
            call=lambda **_kwargs: _Response()
        )
        dotenv = types.ModuleType("dotenv")
        dotenv.load_dotenv = lambda *_args, **_kwargs: None

        spec = importlib.util.spec_from_file_location(
            "embedding_model_dimension_test",
            BACKEND_DIR / "embedding_model.py",
        )
        module = importlib.util.module_from_spec(spec)

        with patch.dict(
            sys.modules,
            {"dashscope": dashscope, "dotenv": dotenv},
        ), patch.dict(
            "os.environ",
            {
                "EMBEDDING_API_KEY": "synthetic-test-key",
                "EMBEDDING_MODEL": "synthetic-test-model",
                "EMBEDDING_DIMENSIONS": "3",
            },
            clear=True,
        ):
            spec.loader.exec_module(module)
            model = module.EmbedddingModel()

            with self.assertRaisesRegex(RuntimeError, "维度"):
                model.encode(["synthetic document text"])


if __name__ == "__main__":
    unittest.main()
