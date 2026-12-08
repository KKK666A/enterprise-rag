import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class FrontendPackageContractTests(unittest.TestCase):
    def test_lockfile_root_matches_package_manifest(self):
        package = json.loads((ROOT / "frontend" / "package.json").read_text())
        lockfile = json.loads(
            (ROOT / "frontend" / "package-lock.json").read_text()
        )

        self.assertEqual(lockfile["lockfileVersion"], 3)
        self.assertTrue(lockfile["requires"])

        locked_root = lockfile["packages"][""]
        self.assertEqual(locked_root["name"], package["name"])
        self.assertEqual(locked_root["version"], package["version"])
        self.assertEqual(
            locked_root["dependencies"], package.get("dependencies", {})
        )
        self.assertEqual(
            locked_root["devDependencies"], package.get("devDependencies", {})
        )


if __name__ == "__main__":
    unittest.main()
