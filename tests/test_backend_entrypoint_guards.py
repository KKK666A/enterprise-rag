import ast
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ENTRYPOINTS = (
    "init_collection.py",
    "milvus_demo.py",
    "text.py",
)


def has_main_guard(tree: ast.Module) -> bool:
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue

        test = node.test
        if not (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == "__main__"
        ):
            continue

        if any(
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and isinstance(statement.value.func, ast.Name)
            and statement.value.func.id == "main"
            for statement in node.body
        ):
            return True

    return False


class BackendEntrypointGuardTests(unittest.TestCase):
    def test_standalone_scripts_only_run_main_when_executed_directly(self):
        for filename in BACKEND_ENTRYPOINTS:
            with self.subTest(filename=filename):
                source = (REPOSITORY_ROOT / "backend" / filename).read_text(
                    encoding="utf-8"
                )
                self.assertTrue(
                    has_main_guard(ast.parse(source, filename=filename)),
                    f"{filename} must guard its main() call",
                )


if __name__ == "__main__":
    unittest.main()
