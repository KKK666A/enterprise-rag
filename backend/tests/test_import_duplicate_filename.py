import ast
import threading
import unittest
from pathlib import Path


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class HTTPException(Exception):
    def __init__(self, status_code, detail):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def load_import_document():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))
    service = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "RagService"
    )
    method = next(
        node
        for node in service.body
        if isinstance(node, ast.FunctionDef) and node.name == "import_document"
    )
    module = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "EMBEDDING_BATCH_SIZE": 10,
        "COLLECTION_NAME": "rag_test_v1",
        "HTTPException": HTTPException,
    }
    exec(compile(module, str(APP_PATH), "exec"), namespace)
    return namespace["import_document"]


class DuplicateFilenameImportTests(unittest.TestCase):
    def test_duplicate_is_rejected_before_embedding_or_writing(self):
        class UnexpectedCall:
            def __getattr__(self, name):
                raise AssertionError(f"duplicate import unexpectedly called {name}")

        service = type("Service", (), {})()
        service.lock = threading.Lock()
        service.ensure_ready = lambda: None
        service.documents = [
            {"id": 7, "text": "Synthetic handbook text.", "source": "handbook.txt"}
        ]
        service.model = UnexpectedCall()
        service.client = UnexpectedCall()

        with self.assertRaises(HTTPException) as raised:
            load_import_document()(service, "handbook.txt", ["Replacement text."])

        self.assertEqual(raised.exception.status_code, 409)


if __name__ == "__main__":
    unittest.main()
