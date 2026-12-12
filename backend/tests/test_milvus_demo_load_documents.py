import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]


def load_demo_module():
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
            "milvus_demo_under_test", BACKEND_DIR / "milvus_demo.py"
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


class LoadDocumentsTests(unittest.TestCase):
    def test_loads_bom_crlf_paragraphs_with_sequential_metadata(self):
        module = load_demo_module()

        with tempfile.TemporaryDirectory() as directory:
            document = Path(directory) / "synthetic-policy.txt"
            document.write_bytes(
                b"\xef\xbb\xbfFirst synthetic paragraph.\r\n\r\n"
                b"  Second synthetic paragraph.  \r\n\r\n\r\n"
            )

            self.assertEqual(
                module.load_documents(document),
                [
                    {
                        "id": 1,
                        "source": "synthetic-policy.txt",
                        "text": "First synthetic paragraph.",
                    },
                    {
                        "id": 2,
                        "source": "synthetic-policy.txt",
                        "text": "Second synthetic paragraph.",
                    },
                ],
            )


if __name__ == "__main__":
    unittest.main()
