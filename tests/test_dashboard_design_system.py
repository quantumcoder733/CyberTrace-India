"""Focused tests for reusable dashboard presentation components."""

import unittest
from unittest.mock import MagicMock, patch

from src.dashboard.components import page_header


class DashboardDesignSystemTests(unittest.TestCase):
    @patch("src.dashboard.components.st.markdown")
    def test_page_header_uses_semantic_markup_and_escapes_dynamic_text(
        self,
        markdown: MagicMock,
    ) -> None:
        page_header("DATA & QUALITY", "<Audit>", "Inspect <b>read-only</b> findings.")

        markup = markdown.call_args.args[0]
        self.assertIn('<header class="cy-hero" aria-labelledby="cy-page-title">', markup)
        self.assertIn("<h1 id=\"cy-page-title\">&lt;Audit&gt;</h1>", markup)
        self.assertIn("DATA &amp; QUALITY", markup)
        self.assertNotIn("<b>read-only</b>", markup)
        self.assertTrue(markdown.call_args.kwargs["unsafe_allow_html"])


if __name__ == "__main__":
    unittest.main()
