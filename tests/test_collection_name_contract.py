import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_backend_module(filename: str) -> ast.Module:
    return ast.parse(
        (ROOT / "backend" / filename).read_text(encoding="utf-8"),
        filename=filename,
    )


class CollectionNameContractTests(unittest.TestCase):
    def test_collection_initializers_target_the_search_collection(self):
        hybrid_tree = parse_backend_module("hybrid_search.py")
        search_collection = next(
            node.value.value
            for node in hybrid_tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "COLLECTION_NAME"
                for target in node.targets
            )
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )

        init_tree = parse_backend_module("init_collection.py")
        imports_shared_name = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "hybrid_search"
            and any(alias.name == "COLLECTION_NAME" for alias in node.names)
            for node in init_tree.body
        )
        self.assertTrue(
            imports_shared_name,
            "init_collection.py must use the collection name used by search",
        )

        demo_tree = parse_backend_module("milvus_demo.py")
        demo_collection_names = [
            node.value.value
            for node in ast.walk(demo_tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "collection_name"
                for target in node.targets
            )
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ]
        self.assertEqual(demo_collection_names, [search_collection])


if __name__ == "__main__":
    unittest.main()
