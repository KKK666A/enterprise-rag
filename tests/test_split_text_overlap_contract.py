import ast
import re
import unittest
from pathlib import Path


def load_split_text():
    source_path = Path(__file__).parents[1] / "backend" / "app.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "split_text"
    )
    namespace = {"re": re, "CHUNK_SIZE": 200, "CHUNK_OVERLAP": 30}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source_path), "exec"), namespace)
    return namespace["split_text"]


split_text = load_split_text()


class SplitTextOverlapContractTest(unittest.TestCase):
    def test_long_paragraph_chunks_keep_configured_overlap(self):
        content = "".join(str(index % 10) for index in range(430))

        chunks = split_text(content)

        self.assertEqual([len(chunk) for chunk in chunks], [200, 200, 90])
        self.assertEqual(chunks[0][-30:], chunks[1][:30])
        self.assertEqual(chunks[1][-30:], chunks[2][:30])


if __name__ == "__main__":
    unittest.main()
