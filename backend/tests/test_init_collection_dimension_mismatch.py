import importlib
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1]


class FakeMilvusClient:
    instances = []

    def __init__(self, **kwargs):
        self.connection = kwargs
        self.created = False
        self.closed = False
        self.__class__.instances.append(self)

    def has_collection(self, *, collection_name):
        return True

    def describe_collection(self, *, collection_name):
        return {
            "fields": [
                {"name": "id", "params": {}},
                {"name": "vector", "params": {"dim": 384}},
            ]
        }

    def create_collection(self, **kwargs):
        self.created = True

    def close(self):
        self.closed = True


class InitCollectionDimensionMismatchTest(unittest.TestCase):
    def setUp(self):
        FakeMilvusClient.instances.clear()
        sys.path.insert(0, str(BACKEND_DIR))
        sys.modules.pop("init_collection", None)

        self.module_patches = patch.dict(
            sys.modules,
            {
                "dotenv": types.SimpleNamespace(load_dotenv=lambda *args, **kwargs: None),
                "hybrid_search": types.SimpleNamespace(COLLECTION_NAME="rag_test_v1"),
                "pymilvus": types.SimpleNamespace(MilvusClient=FakeMilvusClient),
            },
        )
        self.module_patches.start()

    def tearDown(self):
        self.module_patches.stop()
        sys.modules.pop("init_collection", None)
        sys.path.remove(str(BACKEND_DIR))

    def test_existing_collection_with_different_dimension_is_not_modified(self):
        init_collection = importlib.import_module("init_collection")

        with patch.dict(os.environ, {"EMBEDDING_DIMENSIONS": "768"}, clear=True):
            with self.assertRaisesRegex(ValueError, "dimension differs"):
                init_collection.main()

        client = FakeMilvusClient.instances[0]
        self.assertFalse(client.created)
        self.assertTrue(client.closed)


if __name__ == "__main__":
    unittest.main()
