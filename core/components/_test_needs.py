import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import pipeline
from core.components import needs
from core.components.needs import Level
from core.components.translation.api import ApiTranslation
from core.config import load_pipeline, parse_pipeline

CLOUD = "asr.cohere-2b+mt.deepseek-v4.1-flash_prod_cloud_v2_7layer"
HYBRID = "asr.cohere-2b+mt.deepseek-v4.1-flash_prod_hybrid_v2_7layer"
LOCAL = "asr.cohere-2b+mt.hy-mt2-1.8b_prod_local_v2_7layer"
KEY = "OPENROUTER_API_TOKEN"
SECRET = "sk-do-not-print-me"


class NeedsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.gpu = True
        transcriber = "core.components.transcription.cohere.transcriber"
        for target, new in (
            ("core.components.needs._has_gpu", lambda: self.gpu),
            ("core.components.needs.shutil.which", lambda name: f"/bin/{name}"),
            ("core.components.needs.importlib.util.find_spec", lambda name: name),
            (f"{transcriber}.WORKER_PROJECT", self.home),
            (f"{transcriber}.DEFAULT_SPEAKER_MODEL", self.home / "speaker.onnx"),
            (f"{transcriber}.singing.SINGING_MODEL", self.home / "singing.onnx"),
            (f"{transcriber}.DEFAULT_OVERLAP_MODEL", self.home / "o/overlap/model.onnx"),
        ):
            patcher = patch(target, new)
            patcher.start()
            self.addCleanup(patcher.stop)
        environment = patch.dict(os.environ, {"HF_HUB_CACHE": str(self.home / "hub"), KEY: SECRET})
        environment.start()
        self.addCleanup(environment.stop)
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            os.environ.pop(name, None)

    def install(self):
        (self.home / ".venv").mkdir()
        (self.home / "speaker.onnx").write_bytes(b"x")
        (self.home / "singing.onnx").write_bytes(b"x")
        for model in ("CohereLabs--cohere-transcribe-2.0", "tencent--Hy-MT2-1.8B"):
            snapshot = self.home / "hub" / f"models--{model}" / "snapshots" / "abc"
            snapshot.mkdir(parents=True)
            (snapshot / "model.safetensors").write_bytes(b"x")
        gguf = self.home / "hub" / "models--tencent--Hy-MT2-1.8B-GGUF" / "snapshots" / "abc"
        gguf.mkdir(parents=True)
        (gguf / "Hy-MT2-1.8B-Q4_K_M.gguf").write_bytes(b"x")

    def found(self, name):
        return [(m.level, m.what) for m in pipeline.needs(load_pipeline(name))]

    def levels(self, name):
        return [level for level, _ in self.found(name)]

    def test_nothing_is_reported_when_everything_is_there(self):
        self.install()
        for name in (CLOUD, HYBRID, LOCAL, "mock"):
            self.assertEqual(self.found(name), [], name)

    def test_a_new_machine_hears_everything_at_once_but_can_start(self):
        self.assertEqual(self.levels(LOCAL), [Level.NOTE, Level.NOTE, Level.WARN, Level.WARN, Level.NOTE])
        self.assertTrue(any("4.3 GB" in what for _, what in self.found(LOCAL)))

    def test_a_missing_key_stops_only_what_cannot_translate_without_it(self):
        self.install()
        with patch.dict(os.environ, {KEY: " "}):
            self.assertEqual(self.levels(CLOUD), [Level.STOP])
            self.assertEqual(self.levels(HYBRID), [Level.WARN])
            self.assertEqual(self.levels(LOCAL), [])

    def test_the_key_itself_is_never_shown(self):
        self.gpu = False
        for name in (CLOUD, HYBRID):
            self.assertNotIn(SECRET, repr(pipeline.needs(load_pipeline(name))))

    def test_without_a_gpu_the_backup_translator_only_warns(self):
        self.install()
        self.gpu = False
        self.assertEqual(self.levels(LOCAL), [Level.STOP, Level.STOP])
        self.assertEqual(self.levels(HYBRID), [Level.STOP, Level.WARN])

    def test_the_cpu_translator_names_its_program_and_its_download(self):
        self.install()
        settings = {"local_fallback": {"model": "tencent/Hy-MT2-1.8B", "device": "cuda", "cpu_backup": True}}
        with patch.dict(os.environ, {"LETSUR_API_KEY": "x"}):
            self.assertEqual(ApiTranslation.needs(settings), [])
            shutil.rmtree(self.home / "hub" / "models--tencent--Hy-MT2-1.8B-GGUF")
            with patch("core.translator.cpu_hymt.find_program", return_value=None), patch(
                "core.components.needs.shutil.which", return_value=None
            ):
                found = ApiTranslation.needs(settings)
        self.assertEqual([m.level for m in found], [Level.WARN, Level.NOTE])
        self.assertIn("llama-server", found[0].what)
        self.assertIn("Q4_K_M", found[1].what)

    def test_a_missing_model_stops_when_downloads_are_off(self):
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
            self.assertEqual(self.levels(LOCAL).count(Level.STOP), 2)

    def test_overlap_detection_stops_without_its_model(self):
        self.install()
        options = {"name": "cohere", "overlap_detection": True, "model": str(self.home)}
        raw = {
            "pipeline": {"name": "cascade", "transcription": options},
            "commit": "punct",
            "gpu_memory_utilization": 0.3,
        }
        found = pipeline.needs(parse_pipeline(raw, name="t"))
        self.assertEqual([m.level for m in found], [Level.STOP])
        self.assertIn("overlap", found[0].what)

    def test_an_empty_file_counts_as_missing(self):
        path = self.home / "empty.onnx"
        path.touch()
        self.assertEqual(len(needs.file(path, "", "")), 1)


if __name__ == "__main__":
    unittest.main()
