import json
import os
from pathlib import Path
import tempfile
import unittest

from compact_completed import compact,verify


class CompactionTests(unittest.TestCase):
    def fixture(self,root):
        sample=root/'sample-00';sample.mkdir()
        (sample/'request-000.json').write_bytes(b'{"exact":"request bytes"}\n')
        (sample/'raw-000.json').write_bytes(b'{"exact":"raw response bytes"}\n')
        (sample/'turn-000.json').write_bytes(b'{"replay":"must remain loose"}\n')
        return sample

    def test_archive_is_exact_replay_records_remain_and_repeat_is_safe(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);sample=self.fixture(root);original=(sample/'turn-000.json').read_bytes()
            self.assertGreater(compact(root),0)
            index=json.loads((root/'requests-responses.index.json').read_text());verify(root/'requests-responses.tar.gz',index)
            self.assertEqual((sample/'turn-000.json').read_bytes(),original)
            self.assertFalse((sample/'request-000.json').exists());self.assertFalse((sample/'raw-000.json').exists())
            self.assertEqual(compact(root),0)

    def test_damaged_archive_does_not_delete_remaining_originals(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);sample=self.fixture(root);compact(root)
            raw=b'{"exact":"raw response bytes"}\n';(sample/'raw-000.json').write_bytes(raw)
            (root/'requests-responses.tar.gz').write_bytes(b'damaged archive')
            with self.assertRaisesRegex(ValueError,'checksum'):compact(root)
            self.assertEqual((sample/'raw-000.json').read_bytes(),raw)

    def test_shared_parent_evidence_is_never_removed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);sample=self.fixture(root);os.link(sample/'raw-000.json',root/'parent-raw.json')
            with self.assertRaisesRegex(ValueError,'inherited'):compact(root)
            self.assertTrue((sample/'raw-000.json').exists());self.assertTrue((sample/'request-000.json').exists())


if __name__=='__main__':unittest.main()
