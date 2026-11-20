import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isolated_codex import environment


class IsolatedCodexTests(unittest.TestCase):
    def test_clean_mode_preserves_auth_links_and_excludes_instruction_files(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);source=base/'source';source.mkdir()
            (source/'auth.json').write_text('{"test_fixture":true}')
            (source/'config.toml').write_text('')
            (source/'AGENTS.md').write_text('Unwanted benchmark instruction')
            (source/'AGENTS.override.md').write_text('Also unwanted')
            state=base/'clean'
            env=environment(state,source,inherit_instructions=False)
            self.assertEqual(Path(env['CODEX_HOME']),state.resolve())
            self.assertTrue((state/'auth.json').is_symlink())
            self.assertTrue((state/'config.toml').is_symlink())
            self.assertFalse((state/'AGENTS.md').exists())
            self.assertFalse((state/'AGENTS.override.md').exists())
            self.assertFalse(json.loads((state/'benchmark-state.json').read_text())['inherit_instructions'])
            self.assertEqual(environment(state,source,inherit_instructions=False)['CODEX_HOME'],str(state.resolve()))
            with self.assertRaises(ValueError):environment(state,source,inherit_instructions=True)
            legacy=base/'legacy'
            environment(legacy,source)
            self.assertTrue((legacy/'AGENTS.md').is_symlink())
            with self.assertRaises(ValueError):environment(legacy,source,inherit_instructions=False)
            self.assertEqual((source/'AGENTS.md').read_text(),'Unwanted benchmark instruction')


if __name__=='__main__':unittest.main()
