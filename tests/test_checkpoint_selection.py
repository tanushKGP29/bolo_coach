import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from eval.protocol import DEV_BASELINE_TEXTGRID_F1
from training.train_ctc import update_best_checkpoints


class CheckpointSelectionTest(unittest.TestCase):
    def test_f1_and_per_can_select_different_epochs(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            best = {}

            def update(epoch, f1, per):
                save = Mock(return_value=run / f"checkpoint-{epoch:02d}")
                update_best_checkpoints(run, epoch, {"f1": f1, "per": per}, best, save)
                return save.call_count

            def pointer(metric):
                return json.loads((run / f"best_by_{metric}.json").read_text(encoding="utf-8"))

            self.assertEqual(update(1, DEV_BASELINE_TEXTGRID_F1, 0.2), 1)
            self.assertFalse(pointer("f1")["week5_gate_passed"])
            self.assertEqual(update(2, 0.4, 0.3), 1)
            self.assertEqual(update(3, 0.35, 0.18), 1)
            self.assertEqual(update(4, 0.4, 0.25), 1)
            self.assertEqual(update(5, 0.4, 0.25), 0)
            self.assertEqual(update(6, 0.35, 0.18), 0)
            self.assertEqual(pointer("f1")["checkpoint"], "checkpoint-04")
            self.assertTrue(pointer("f1")["week5_gate_passed"])
            self.assertEqual(pointer("per")["checkpoint"], "checkpoint-03")
