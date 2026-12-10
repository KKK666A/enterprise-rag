import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]


def load_milvus_demo():
    stubs = {
        "dotenv": types.SimpleNamespace(load_dotenv=lambda *args, **kwargs: None),
        "pymilvus": types.SimpleNamespace(MilvusClient=object),
        "embedding_model": types.SimpleNamespace(EmbedddingModel=object),
        "text": types.ModuleType("text"),
    }
    previous = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)

    try:
        spec = importlib.util.spec_from_file_location(
            "milvus_demo_for_test", BACKEND_DIR / "milvus_demo.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, old_module in previous.items():
            if old_module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old_module


class LoadDocumentsTest(unittest.TestCase):
    def test_loads_bom_file_into_numbered_nonempty_paragraphs(self):
        module = load_milvus_demo()

        with tempfile.TemporaryDirectory() as temp_dir:
            document_path = Path(temp_dir) / "synthetic-policy.txt"
            document_path.write_text(
                "\ufeffFirst synthetic paragraph.\r\n\r\n  \r\n\r\nSecond paragraph.  ",
                encoding="utf-8",
            )

            documents = module.load_documents(document_path)

        self.assertEqual(
            documents,
            [
                {
                    "id": 1,
                    "source": "synthetic-policy.txt",
                    "text": "First synthetic paragraph.",
                },
                {
                    "id": 2,
                    "source": "synthetic-policy.txt",
                    "text": "Second paragraph.",
                },
            ],
        )


if __name__ == "__main__":
    unittest.main()
