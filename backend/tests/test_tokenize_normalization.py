import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


HYBRID_SEARCH_PATH = Path(__file__).parents[1] / "hybrid_search.py"


def load_hybrid_search(tokenizer):
    stubs = {
        "jieba": types.SimpleNamespace(lcut=tokenizer),
        "dotenv": types.SimpleNamespace(load_dotenv=lambda *args, **kwargs: None),
        "pymilvus": types.SimpleNamespace(MilvusClient=object),
        "rank_bm25": types.SimpleNamespace(BM25Okapi=object),
        "embedding_model": types.SimpleNamespace(EmbedddingModel=object),
    }
    spec = importlib.util.spec_from_file_location(
        "hybrid_search_tokenize_test", HYBRID_SEARCH_PATH
    )
    module = importlib.util.module_from_spec(spec)

    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)

    return module


class TokenizeNormalizationTests(unittest.TestCase):
    def test_lowercases_and_filters_non_searchable_tokens(self):
        hybrid_search = load_hybrid_search(lambda text: [])
        stop_word = next(iter(hybrid_search.STOP_WORDS))
        received = []

        def tokenize_with_stop_word(text):
            received.append(text)
            return ["alpha", stop_word, " ", "!!!", "beta_2", "知识"]

        hybrid_search.jieba.lcut = tokenize_with_stop_word

        self.assertEqual(
            hybrid_search.tokenize("Alpha QUERY"),
            ["alpha", "beta_2", "知识"],
        )
        self.assertEqual(received, ["alpha query"])


if __name__ == "__main__":
    unittest.main()
