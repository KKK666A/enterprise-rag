import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class QueryLengthContractTests(unittest.TestCase):
    def test_frontend_and_backend_share_query_length_limit(self):
        backend = (ROOT / "backend" / "app.py").read_text(encoding="utf-8")
        frontend = (ROOT / "frontend" / "src" / "App.vue").read_text(
            encoding="utf-8"
        )

        backend_match = re.search(
            r"question:\s*str\s*=\s*Field\([^)]*max_length=(\d+)",
            backend,
        )
        frontend_match = re.search(
            r'id="question"[\s\S]*?\bmaxlength="(\d+)"',
            frontend,
        )

        self.assertIsNotNone(backend_match, "backend query limit was not found")
        self.assertIsNotNone(frontend_match, "frontend query limit was not found")
        self.assertEqual(backend_match.group(1), frontend_match.group(1))


if __name__ == "__main__":
    unittest.main()
