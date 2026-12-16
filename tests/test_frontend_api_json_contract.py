import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
API_SOURCE = (REPOSITORY_ROOT / "frontend" / "src" / "api.js").read_text(
    encoding="utf-8"
)


class FrontendApiJsonContractTests(unittest.TestCase):
    def test_non_multipart_requests_use_json_encoding(self):
        """Query requests must match the backend's JSON request model."""
        self.assertIn("body instanceof FormData", API_SOURCE)
        self.assertIn("headers: { 'Content-Type': 'application/json' }", API_SOURCE)
        self.assertIn("JSON.stringify(body)", API_SOURCE)


if __name__ == "__main__":
    unittest.main()
