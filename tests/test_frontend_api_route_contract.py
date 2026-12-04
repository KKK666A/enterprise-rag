import ast
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class FrontendApiRouteContractTests(unittest.TestCase):
    def test_frontend_post_routes_are_exposed_by_backend(self):
        backend_source = (ROOT / "backend" / "app.py").read_text(encoding="utf-8")
        frontend_source = (ROOT / "frontend" / "src" / "App.vue").read_text(
            encoding="utf-8"
        )

        tree = ast.parse(backend_source)
        backend_post_routes = {
            decorator.args[0].value
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            for decorator in node.decorator_list
            if (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and isinstance(decorator.func.value, ast.Name)
                and decorator.func.value.id == "app"
                and decorator.func.attr == "post"
                and decorator.args
                and isinstance(decorator.args[0], ast.Constant)
                and isinstance(decorator.args[0].value, str)
            )
        }
        frontend_post_routes = set(
            re.findall(r"\bpost\(\s*['\"](/api/[^'\"]+)['\"]", frontend_source)
        )

        self.assertEqual(
            frontend_post_routes,
            {"/api/documents", "/api/query"},
            "Update this contract when the frontend intentionally changes API calls.",
        )
        self.assertTrue(frontend_post_routes <= backend_post_routes)


if __name__ == "__main__":
    unittest.main()
