import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def create_collection_keywords(path: Path) -> dict[str, object]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "create_collection"
        ):
            return {
                keyword.arg: ast.literal_eval(keyword.value)
                for keyword in node.keywords
                if keyword.arg in {
                    "primary_field_name",
                    "auto_id",
                    "vector_field_name",
                    "metric_type",
                    "enable_dynamic_field",
                    "consistency_level",
                }
            }

    raise AssertionError(f"No create_collection call found in {path}")


class CollectionSchemaContractTests(unittest.TestCase):
    def test_initializers_use_the_same_collection_schema(self):
        initializer = create_collection_keywords(ROOT / "backend" / "init_collection.py")
        demo_loader = create_collection_keywords(ROOT / "backend" / "milvus_demo.py")

        expected = {
            "primary_field_name": "id",
            "auto_id": False,
            "vector_field_name": "vector",
            "metric_type": "COSINE",
            "enable_dynamic_field": True,
            "consistency_level": "Strong",
        }
        self.assertEqual(initializer, expected)
        self.assertEqual(demo_loader, expected)


if __name__ == "__main__":
    unittest.main()
