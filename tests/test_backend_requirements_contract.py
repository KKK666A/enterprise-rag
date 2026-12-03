"""Keep backend imports aligned with the declared runtime dependencies."""

import ast
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"

# Import names and distribution names differ for these packages.
IMPORT_TO_DISTRIBUTION = {
    "dotenv": "python-dotenv",
    "pydantic": "fastapi",
    "rank_bm25": "rank-bm25",
}
STANDARD_LIBRARY = {
    "contextlib",
    "http",
    "os",
    "pathlib",
    "re",
    "threading",
}


def declared_requirements() -> set[str]:
    requirements = set()
    for line in (BACKEND / "requirements.txt").read_text(encoding="utf-8").splitlines():
        requirement = line.split("#", 1)[0].strip()
        if not requirement:
            continue
        name = re.split(r"[<>=!~\[]", requirement, maxsplit=1)[0].strip().lower()
        requirements.add(name)
    return requirements


def third_party_imports() -> set[str]:
    imports = set()
    local_modules = {path.stem for path in BACKEND.glob("*.py")}

    for path in BACKEND.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".", 1)[0])

    return imports - STANDARD_LIBRARY - local_modules


class BackendRequirementsContractTests(unittest.TestCase):
    def test_every_third_party_import_has_a_requirement(self):
        requirements = declared_requirements()
        missing = {
            module: IMPORT_TO_DISTRIBUTION.get(module, module.replace("_", "-"))
            for module in third_party_imports()
            if IMPORT_TO_DISTRIBUTION.get(module, module.replace("_", "-"))
            not in requirements
        }

        self.assertEqual({}, missing)


if __name__ == "__main__":
    unittest.main()
