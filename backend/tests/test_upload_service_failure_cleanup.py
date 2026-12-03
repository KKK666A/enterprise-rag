import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock


BACKEND = Path(__file__).resolve().parents[1]


class HTTPException(Exception):
    def __init__(self, status_code, detail):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class FakeFastAPI:
    def __init__(self, **_kwargs):
        pass

    def get(self, *_args, **_kwargs):
        return lambda function: function

    post = get


class UploadServiceFailureCleanupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_modules = {
            name: sys.modules.get(name)
            for name in (
                "app", "dotenv", "fastapi", "fastapi.responses", "pydantic",
                "pymilvus", "rank_bm25", "embedding_model", "hybrid_search",
            )
        }

        fastapi = types.ModuleType("fastapi")
        fastapi.FastAPI = FakeFastAPI
        fastapi.File = lambda *args, **kwargs: None
        fastapi.HTTPException = HTTPException
        fastapi.Request = object
        fastapi.UploadFile = object

        responses = types.ModuleType("fastapi.responses")
        responses.RedirectResponse = lambda **kwargs: kwargs

        pydantic = types.ModuleType("pydantic")
        pydantic.BaseModel = type("BaseModel", (), {})
        pydantic.Field = lambda **kwargs: None

        hybrid_search = types.ModuleType("hybrid_search")
        hybrid_search.COLLECTION_NAME = "synthetic_collection"
        for name in ("tokenize", "read_documents", "bm25_search", "vector_search", "rrf_fusion"):
            setattr(hybrid_search, name, Mock())

        stubs = {
            "dotenv": types.SimpleNamespace(load_dotenv=Mock()),
            "fastapi": fastapi,
            "fastapi.responses": responses,
            "pydantic": pydantic,
            "pymilvus": types.SimpleNamespace(MilvusClient=Mock()),
            "rank_bm25": types.SimpleNamespace(BM25Okapi=Mock()),
            "embedding_model": types.SimpleNamespace(EmbedddingModel=Mock()),
            "hybrid_search": hybrid_search,
        }
        sys.modules.update(stubs)
        sys.path.insert(0, str(BACKEND))
        cls.app = importlib.import_module("app")

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(str(BACKEND))
        for name, module in cls.original_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

    def test_upload_stream_closes_when_import_service_fails(self):
        stream = Mock()
        stream.read.return_value = b"Synthetic handbook paragraph."
        upload = types.SimpleNamespace(filename="synthetic.txt", file=stream)
        service = Mock()
        service.import_document.side_effect = RuntimeError("synthetic outage")
        request = types.SimpleNamespace(
            app=types.SimpleNamespace(state=types.SimpleNamespace(rag=service))
        )

        with self.assertRaises(HTTPException) as raised:
            self.app.upload_document(request, upload)

        self.assertEqual(raised.exception.status_code, 502)
        stream.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
