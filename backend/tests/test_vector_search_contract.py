import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock


BACKEND_DIR = Path(__file__).resolve().parents[1]


def load_hybrid_search():
    stubs = {
        "jieba": types.SimpleNamespace(lcut=lambda text: text.split()),
        "dotenv": types.SimpleNamespace(load_dotenv=lambda *args, **kwargs: None),
        "pymilvus": types.SimpleNamespace(MilvusClient=object),
        "rank_bm25": types.SimpleNamespace(BM25Okapi=object),
        "embedding_model": types.SimpleNamespace(EmbedddingModel=object),
    }
    previous = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location(
            "hybrid_search_under_test", BACKEND_DIR / "hybrid_search.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, original in previous.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


class VectorSearchContractTest(unittest.TestCase):
    def test_search_uses_configured_collection_and_maps_hit_metadata(self):
        module = load_hybrid_search()
        model = Mock()
        model.encode_query.return_value = [0.25, 0.75]
        client = Mock()
        client.search.return_value = [[{
            "id": 17,
            "distance": 0.91,
            "entity": {"text": "Synthetic policy excerpt", "source": "policy.txt"},
        }]]

        result = module.vector_search("synthetic question", client, model)

        model.encode_query.assert_called_once_with("synthetic question")
        client.search.assert_called_once_with(
            collection_name=module.COLLECTION_NAME,
            data=[[0.25, 0.75]],
            anns_field="vector",
            limit=module.RECALL_K,
            search_params={"metric_type": "COSINE"},
            output_fields=["text", "source"],
            consistency_level="Strong",
        )
        self.assertEqual(result, [{
            "id": 17,
            "score": 0.91,
            "text": "Synthetic policy excerpt",
            "source": "policy.txt",
        }])


if __name__ == "__main__":
    unittest.main()
