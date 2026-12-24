import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from commitment_lab.__main__ import main

CONFIG = str(Path(__file__).resolve().parents[1] / "examples/distributor.json")


class CommandTests(unittest.TestCase):
    def test_config_and_flags(self):
        with redirect_stdout(io.StringIO()) as stream:
            main(["solve", "--config", CONFIG, "--risk", "0", "--curve"])
        plan = json.loads(stream.getvalue())
        self.assertEqual(plan["inputs"]["risk"], 0)
        self.assertEqual(plan["chosen"]["cases"], 4)
        self.assertEqual(len(plan["curve"]), 17)
        self.assertEqual(plan["inputs"]["demand"], 96)

    def test_audit_exit(self):
        with redirect_stdout(io.StringIO()) as stream:
            main(["audit", "--config", CONFIG])
        audit = json.loads(stream.getvalue())
        self.assertLess(audit["planned"]["absolute_error"], 1e-5)

    def test_reject_invalid_configuration(self):
        for flags in [["--late", "1.2"], ["--risk", "nan"],
                      ["--config", CONFIG, "--out", CONFIG]]:
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as err:
                    main(["solve", *flags])
                self.assertEqual(err.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
