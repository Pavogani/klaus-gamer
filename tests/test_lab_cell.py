"""The lab cell runs on Kaggle, where this repository is not present."""
import ast
import sys
import unittest
from pathlib import Path

KAGGLE = Path(__file__).resolve().parent.parent / "kaggle"
sys.path.insert(0, str(KAGGLE))
import build_eval  # noqa: E402


class LabCell(unittest.TestCase):
    def test_needs_no_builder_file(self):
        names = set()
        for node in ast.walk(ast.parse(build_eval.LAB)):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module)
        self.assertIn("real_games", names)          # written next to the notebook by the cells before it
        self.assertEqual(names & {p.stem for p in KAGGLE.glob("*.py")}, set())


if __name__ == "__main__":
    unittest.main()
