import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPOSITORY_ROOT / "backend"


class BackendPythonSyntaxTests(unittest.TestCase):
    def test_all_backend_python_sources_compile(self):
        sources = sorted(BACKEND_ROOT.rglob("*.py"))
        self.assertTrue(sources, "expected at least one backend Python source file")

        for source in sources:
            with self.subTest(source=source.relative_to(REPOSITORY_ROOT)):
                compile(source.read_bytes(), str(source), "exec")


if __name__ == "__main__":
    unittest.main()
