import ast
import unittest
from pathlib import Path
from types import SimpleNamespace


BACKEND_APP = Path(__file__).parents[1] / "backend" / "app.py"


def _filename_expression():
    tree = ast.parse(BACKEND_APP.read_text(encoding="utf-8"))
    upload = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "upload_document"
    )

    assignment = next(
        node
        for node in ast.walk(upload)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "filename"
            for target in node.targets
        )
    )
    return ast.Expression(assignment.value)


class UploadFilenameSanitizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expression = compile(_filename_expression(), str(BACKEND_APP), "eval")

    def normalize(self, value):
        synthetic_file = SimpleNamespace(filename=value)
        return eval(self.expression, {"file": synthetic_file})

    def test_path_components_are_removed_before_source_metadata_is_saved(self):
        cases = {
            r"C:\incoming\policy.txt": "policy.txt",
            "/tmp/incoming/policy.txt": "policy.txt",
            "policy.txt": "policy.txt",
        }

        for supplied, expected in cases.items():
            with self.subTest(supplied=supplied):
                self.assertEqual(self.normalize(supplied), expected)


if __name__ == "__main__":
    unittest.main()
