import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"


class EnvExampleContractTests(unittest.TestCase):
    def test_example_lists_every_environment_variable_used_by_backend(self):
        implementation_keys = set()

        for path in BACKEND.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                    and node.func.attr == "getenv"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    implementation_keys.add(node.args[0].value)

        example_keys = {
            line.split("=", 1)[0].strip()
            for line in (BACKEND / ".env.example").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }

        self.assertEqual(example_keys, implementation_keys)


if __name__ == "__main__":
    unittest.main()
