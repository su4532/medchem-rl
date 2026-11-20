import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier_replicate_execute import archive_payload


class ArchiveEvidenceTest(unittest.TestCase):
    def test_nested_receipts_and_pinned_logs_survive_packaging(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            evidence=['replicate-1/extension/archive-and-relocation-verification.json',
                      'replicate-1/extension/archive-receipt.json']
            amendments=['amendments/recovery/tests.log']
            mutable=['archive-files.json','archive-receipt.json',
                     'archive-and-relocation-verification.json','controller.log','runner.lock']
            for name in evidence+amendments+mutable:
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('{}')
            (root/'benchmark.json').write_text(json.dumps(dict(
                evidence_sha256={name:'test' for name in evidence},
                transport_amendment_files_sha256={name:'test' for name in amendments})))
            selected={str(path.relative_to(root)) for path in archive_payload(root)}
            self.assertTrue(set(evidence+amendments)<=selected)
            self.assertFalse(set(mutable)&selected)

    def test_missing_required_evidence_rejects_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'benchmark.json').write_text(json.dumps(dict(evidence_sha256={'missing.json':'test'})))
            with self.assertRaisesRegex(ValueError,'Archive omits required evidence'):
                archive_payload(root)


if __name__=='__main__':unittest.main()
