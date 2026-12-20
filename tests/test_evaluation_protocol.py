from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import json

from eval import protocol


class EvaluationProtocolTest(unittest.TestCase):
    def test_dev_reads_only_the_frozen_validation_partition(self):
        with patch.object(protocol, "_rows") as read:
            protocol.dev_rows()
        read.assert_called_once_with("validation", protocol.DEV_SPEAKERS, 899, "SVBI")

    def test_final_requires_a_dev_receipt_and_can_only_be_reserved_once(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            read = Mock()
            with patch.multiple(protocol, DEV_DIR=path, FINAL_LOCK=path / "final.json", _rows=read):
                with self.assertRaisesRegex(ValueError, "dev scoring"):
                    protocol.open_final_test("checkpoint")
                read.assert_not_called()
                (path / "checkpoint.json").write_text(json.dumps({
                    "protocol": protocol.VERSION, "checkpoint": "checkpoint", "split": "validation",
                }), encoding="utf-8")
                protocol.open_final_test("checkpoint")
                self.assertTrue(protocol.FINAL_LOCK.exists())
                with self.assertRaisesRegex(RuntimeError, "already been reserved"):
                    protocol.open_final_test("checkpoint")
                read.assert_called_once_with("test", protocol.TEST_SPEAKERS, 900, "TNI")
