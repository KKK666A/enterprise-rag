import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class InitCollectionResourceCleanupTest(unittest.TestCase):
    def test_main_closes_milvus_client_in_finally(self):
        source = (ROOT / "backend" / "init_collection.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)
        main = next(
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "main"
        )

        cleanup_calls = []
        for node in ast.walk(main):
            if not isinstance(node, ast.Try):
                continue
            for final_node in ast.walk(ast.Module(body=node.finalbody, type_ignores=[])):
                if not isinstance(final_node, ast.Call):
                    continue
                if (
                    isinstance(final_node.func, ast.Attribute)
                    and isinstance(final_node.func.value, ast.Name)
                    and final_node.func.value.id == "client"
                    and final_node.func.attr == "close"
                    and not final_node.args
                    and not final_node.keywords
                ):
                    cleanup_calls.append(final_node)

        self.assertTrue(
            cleanup_calls,
            "main() must close the Milvus client from a finally block",
        )


if __name__ == "__main__":
    unittest.main()
