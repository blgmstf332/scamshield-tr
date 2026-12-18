import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class SmokeScriptTests(unittest.TestCase):

    def test_fake_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "r.csv"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "smoke_test.py"), "--fake", "--out", str(out)],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Karışıklık matrisi", proc.stdout)
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
