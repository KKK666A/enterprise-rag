import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
API_SOURCE = (REPOSITORY_ROOT / "frontend" / "src" / "api.js").read_text(
    encoding="utf-8"
)


class FrontendApiRelativeUrlTests(unittest.TestCase):
    def test_api_wrapper_does_not_hard_code_a_backend_origin(self):
        """The Vite proxy must remain the single backend origin in development."""
        self.assertNotRegex(API_SOURCE, r"https?://")

    def test_api_wrapper_posts_to_the_supplied_relative_path(self):
        self.assertIn("fetch(path", API_SOURCE)


if __name__ == "__main__":
    unittest.main()
