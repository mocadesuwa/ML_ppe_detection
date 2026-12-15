"""Dataset checks and review require explicit inputs."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data import check_dataset, review_dataset


class TaskCleanupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_cli_requires_explicit_task_inputs_before_any_work(self):
        cases = (
            (check_dataset.main, ["check"], "--data"),
            (review_dataset.main, ["review"], "--data"),
        )
        for main, argv, required in cases:
            stderr = io.StringIO()
            with (
                self.subTest(command=argv[0]),
                patch("sys.argv", argv),
                contextlib.redirect_stderr(stderr),
                self.assertRaises(SystemExit) as error,
            ):
                main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn(required, stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())
        self.assertEqual(list(self.root.iterdir()), [])
