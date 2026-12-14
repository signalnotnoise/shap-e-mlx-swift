"""Checks for scripts/verify_docs.py.

The checker must judge the working tree. It must not ask git whether
verified_commit is an ancestor of HEAD.
"""

from __future__ import annotations

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import verify_docs  # noqa: E402


class VerifyDocsTests(unittest.TestCase):
    def test_checker_does_not_consult_git_history(self) -> None:
        source = Path(verify_docs.__file__).read_text(encoding="utf-8")
        for forbidden in ("merge-base", "rev-list", "is-ancestor", "subprocess"):
            self.assertNotIn(forbidden, source)

    def test_tools_version_matches_manifest_instead_of_a_fixed_version(self) -> None:
        metadata = dict.fromkeys(("repo", "branch", "verified_commit", "verified_commit_note", "mlx_swift_constraint"), "test")
        graph = {"metadata": metadata, "nodes": [], "location_index": {}, "edges": []}
        for declared, recorded, expected_error in [("6.3", "6.3", False), ("6.4", "6.4", False), ("6.3", "6.2", True)]:
            with self.subTest(declared=declared, recorded=recorded):
                metadata["swift_tools_version"] = recorded
                errors = []
                with patch.object(verify_docs, "lines_of", return_value=[f"// swift-tools-version: {declared}"]):
                    verify_docs.check_graph(graph, errors)
                self.assertEqual(bool(errors), expected_error)

    def test_pin_citation_rejects_the_import_lines(self) -> None:
        line = (
            "`scripts/fetch_weights.py:23-24` pins `signalNotNoise/shap-e-mlx` "
            "at revision `d71f70a09b9c03535188d006a719edda5c19a6eb`."
        )
        match = next(verify_docs.CITATION.finditer(line))
        tokens = verify_docs.adjacent_source_tokens(line, match.start(), match.end(), len(line), None)
        self.assertIn("signalNotNoise/shap-e-mlx", tokens)
        imports = "import sys\nfrom pathlib import Path"
        self.assertFalse(any(token in imports for token in tokens))
        pins = (
            'DEFAULT_REPO_ID = "signalNotNoise/shap-e-mlx"\n'
            'DEFAULT_REVISION = "d71f70a09b9c03535188d006a719edda5c19a6eb"'
        )
        self.assertTrue(any(token in pins for token in tokens))


if __name__ == "__main__":
    unittest.main()
