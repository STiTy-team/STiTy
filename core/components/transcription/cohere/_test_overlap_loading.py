import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from core.components.overlap.powerset import DEFAULT_OVERLAP_MODEL

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
LOAD_LIKE_THE_WORKER = (
    f"import sys; sys.path[0] = {str(HERE)!r}; import worker; "
    "print(type(worker.load_overlap_detector()).__name__)"
)


class OverlapLoadingTest(unittest.TestCase):
    def run_as_worker(self, code):
        with tempfile.TemporaryDirectory() as elsewhere:
            return subprocess.run(
                [sys.executable, "-c", code], cwd=elsewhere, env={"HOME": str(Path.home())},
                capture_output=True, text=True, timeout=120,
            )

    @unittest.skipUnless(DEFAULT_OVERLAP_MODEL.is_file(), "overlap model not installed")
    def test_the_worker_finds_the_detector_without_the_repo_on_its_path(self):
        done = self.run_as_worker(LOAD_LIKE_THE_WORKER)
        self.assertEqual(done.stdout.strip(), "PowersetOverlapDetector", done.stderr[-800:])

    def test_a_missing_model_is_an_error(self):
        missing = LOAD_LIKE_THE_WORKER.replace(
            "print(",
            f"sys.path.append({str(REPO)!r}); import core.components.overlap.powerset as p; "
            "from pathlib import Path; p.DEFAULT_OVERLAP_MODEL = Path('/nowhere.onnx'); print(",
        )
        done = self.run_as_worker(missing)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("overlap_detection is on, but /nowhere.onnx does not load", done.stderr)


if __name__ == "__main__":
    unittest.main()
