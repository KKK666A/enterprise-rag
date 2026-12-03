import ast
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "backend" / "app.py"
SAMPLE_PATH = ROOT / "backend" / "data.txt"


def load_upload_contract():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    namespace = {"re": re}

    wanted = {"MAX_FILE_BYTES", "MAX_CHUNKS", "CHUNK_SIZE", "CHUNK_OVERLAP"}
    nodes = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id in wanted
                for target in node.targets
            )
        )
        or isinstance(node, ast.FunctionDef) and node.name == "split_text"
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), APP_PATH, "exec"), namespace)
    return namespace


class SampleDocumentContractTests(unittest.TestCase):
    def test_quickstart_sample_is_accepted_by_upload_contract(self):
        contract = load_upload_contract()
        raw = SAMPLE_PATH.read_bytes()
        content = raw.decode("utf-8-sig")

        self.assertLessEqual(len(raw), contract["MAX_FILE_BYTES"])
        self.assertIn("虚构测试资料", content)

        chunks = contract["split_text"](content)
        self.assertTrue(chunks)
        self.assertLessEqual(len(chunks), contract["MAX_CHUNKS"])
        self.assertTrue(all(len(chunk) <= contract["CHUNK_SIZE"] for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
