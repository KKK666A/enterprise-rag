import ast
import re
import unittest
from pathlib import Path


APP_PATH = Path(__file__).parents[1] / "app.py"


def load_split_text():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    selected_nodes = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id in {"CHUNK_SIZE", "CHUNK_OVERLAP"}
                for target in node.targets
            )
        )
        or (isinstance(node, ast.FunctionDef) and node.name == "split_text")
    ]
    namespace = {"re": re}
    exec(compile(ast.Module(selected_nodes, type_ignores=[]), APP_PATH, "exec"), namespace)
    return namespace["split_text"]


class SplitTextNewlineNormalizationTests(unittest.TestCase):
    def test_blank_lines_split_paragraphs_for_all_common_newlines(self):
        split_text = load_split_text()

        for newline in ("\n", "\r\n", "\r"):
            with self.subTest(newline=repr(newline)):
                content = f"First synthetic policy.{newline}{newline}Second synthetic policy."
                self.assertEqual(
                    split_text(content),
                    ["First synthetic policy.", "Second synthetic policy."],
                )


if __name__ == "__main__":
    unittest.main()
