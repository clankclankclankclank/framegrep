import contextlib
import io
import sys
import types
import unittest
from unittest.mock import Mock, patch

from framegrep import cli


class SearchCommandTests(unittest.TestCase):
    def test_blank_queries_fail_before_opening_database(self):
        for query in ("", "   ", "\t\n"):
            with self.subTest(query=query):
                with patch.object(cli.dbm, "connect") as connect:
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr):
                        with self.assertRaises(SystemExit) as exc:
                            cli.main(["search", query])
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn("search query must not be empty", stderr.getvalue())
                    connect.assert_not_called()

    def test_padded_query_uses_same_text_as_web_search(self):
        # Stub the search engine so this CLI test doesn't load ML models.
        module = types.ModuleType("framegrep.search")
        module.Index = Mock()
        module.Index.return_value.search.return_value = []
        with patch.dict(sys.modules, {"framegrep.search": module}):
            with patch.object(cli.dbm, "connect"):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    cli.main(["search", "  whiteboard  ", "--json"])
        module.Index.return_value.search.assert_called_once_with("whiteboard", limit=10)
        self.assertEqual(output.getvalue().strip(), "[]")

    def test_server_failure_closes_database(self):
        with patch.object(cli.dbm, "connect") as connect:
            with patch("framegrep.server.serve", side_effect=OSError("busy")):
                with self.assertRaises(OSError):
                    cli.main(["serve"])
            connect.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
