import ast
import unittest
from pathlib import Path


APP_PATH = Path(__file__).parents[1] / "backend" / "app.py"


class AppStartupConfigurationTest(unittest.TestCase):
    def test_lifespan_loads_backend_env_before_constructing_service(self):
        tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
        lifespan = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
            and node.name == "lifespan"
        )

        load_call = next(
            node
            for node in lifespan.body
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "load_dotenv"
        ).value
        self.assertEqual(len(load_call.args), 1)
        self.assertIsInstance(load_call.args[0], ast.Call)
        self.assertEqual(load_call.args[0].func.attr, "with_name")
        self.assertEqual(load_call.args[0].args[0].value, ".env")
        override_value = next(
            keyword for keyword in load_call.keywords if keyword.arg == "override"
        ).value
        self.assertIsInstance(override_value, ast.Constant)
        self.assertIs(override_value.value, True)

        service_index = next(
            index
            for index, node in enumerate(lifespan.body)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "service"
                for target in node.targets
            )
        )
        load_index = next(
            index
            for index, node in enumerate(lifespan.body)
            if node.value is load_call
        )
        self.assertLess(load_index, service_index)


if __name__ == "__main__":
    unittest.main()
