import subprocess
import unittest
from pathlib import Path


class RuntimeArtifactIgnoreTest(unittest.TestCase):
    """Keep generated local artifacts out of commits."""

    REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
    RUNTIME_PATHS = (
        "backend/.venv/Lib/site-packages/example.py",
        "frontend/node_modules/example/index.js",
        "frontend/dist/assets/index.js",
        "uploads/example.txt",
        "volumes/milvus/data.db",
        "logs/backend.log",
    )

    def test_runtime_paths_are_ignored(self):
        for path in self.RUNTIME_PATHS:
            with self.subTest(path=path):
                result = subprocess.run(
                    ["git", "check-ignore", "--quiet", "--", path],
                    cwd=self.REPOSITORY_ROOT,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
