import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class StandaloneDocumentLoaderTests(unittest.TestCase):
    def test_load_documents_strips_bom_and_skips_blank_paragraphs(self):
        dependency_stubs = {
            "dotenv": types.SimpleNamespace(load_dotenv=lambda *args, **kwargs: None),
            "pymilvus": types.SimpleNamespace(MilvusClient=object),
            "embedding_model": types.SimpleNamespace(EmbedddingModel=object),
            "text": types.ModuleType("text"),
        }
        previous_modules = {
            name: sys.modules.get(name) for name in dependency_stubs
        }
        sys.modules.update(dependency_stubs)

        try:
            spec = importlib.util.spec_from_file_location(
                "milvus_demo_for_test",
                REPOSITORY_ROOT / "backend" / "milvus_demo.py",
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            with tempfile.TemporaryDirectory() as directory:
                document = Path(directory) / "synthetic-policy.txt"
                document.write_text(
                    "\ufeffFirst synthetic paragraph.\r\n\r\n   \r\n\r\n"
                    "Second synthetic paragraph.\r\n",
                    encoding="utf-8",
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
        finally:
            for name, previous in previous_modules.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous


if __name__ == "__main__":
    unittest.main()
