"""Small offline checks. No training, downloads or GPU required."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from build_demo import ROOT, evidence, export_rfid
from protocol import RFID_VERSION, check_video_keys, rfid_samples, rgb_samples


class ExportTests(unittest.TestCase):
    def test_rgb_selection(self):
        keys = [s.key for s in rgb_samples()]
        self.assertEqual(len(keys), 600)
        check_video_keys(keys)
        for wrong in (keys[:-1], keys[:-1] + keys[:1], keys[:-1] + ["02_01_01"]):
            with self.assertRaises(ValueError):
                check_video_keys(wrong)

    def test_archived_metrics(self):
        rebuilt = json.loads(json.dumps(evidence(ROOT / "experiments/results")))
        self.assertEqual(rebuilt, json.loads((ROOT / "data/gpu-evidence.json").read_text()))

    def test_subset_and_trial_order(self):
        # Mark each input row by its position so a shifted recording can be detected.
        samples = rfid_samples()
        rows = np.arange(len(samples), dtype="<f4")
        index = {s.key: i for i, s in enumerate(samples)}
        manifest = json.loads((ROOT / "data/manifest.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / "rf_manifest.json").write_text(json.dumps(
                dict(source=RFID_VERSION, browser_source_sha256="fixture")))
            np.savez(cache / "rf_features.npz", keys=[s.key for s in samples],
                     subjects=[s.subject for s in samples], labels=[s.action for s in samples],
                     features=np.broadcast_to(rows[:, None], (len(samples), 136)))
            np.save(cache / "rf_phase.npy", np.broadcast_to(rows[:, None, None], (len(samples), 23, 148)))
            export_rfid(cache, cache)
            actual = json.loads((cache / "manifest.json").read_text())
            self.assertEqual(actual, dict(manifest, ordered_source_sha256="fixture"))
            for part, name, width in (("entries", "features", 136), ("demo", "recordings", 23 * 148)):
                expected = [index["{subject:02d}_{label:02d}_{trial:02d}".format(**r)] for r in manifest[part]]
                matrix = np.fromfile(cache / (name + ".f32"), dtype="<f4").reshape(len(expected), width)
                np.testing.assert_array_equal(matrix[:, 0], expected)


if __name__ == "__main__":
    unittest.main()
