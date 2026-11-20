"""Isolated exact-manifest allowlist controls; no production reconcile/publish."""
import ast
import difflib
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

BASE = 'a29a6d40b4a6e48c41a433f4d206fe40831bce8a2673d814d6c4529bcee48196'
PROPOSED = '0470b61ffc6e303394a774b626efdb9640ee69f8736c9e724c0f4770d394f090'
NEW = '0ad1b3b2787c3900386ea075e07babb1cbb0e49e737095b44b022f0dff06912b'
PID = 'bindingdb_patents_7f28d1d1275da10f'
ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / 'bindingdb_campaigns'
SOURCE = CAMPAIGN / 'src/publish_candidate_additions.py'
PATCH = CAMPAIGN / 'reports/progress/publisher_7f28_allowlist_unapplied.patch'
MANIFEST = CAMPAIGN / 'src/candidate_retry_7f28_component0_pins.json'
OLD_MANIFESTS = [
    'candidate_retry_94d927d49e8c5e83_pins.json',
    'candidate_retry_84b2f227099f570b_pins.json',
    'candidate_retry_7d94_component2_pins.json',
    'candidate_retry_7d94_component4_pins.json',
]
ANCHOR = "    '537edab38f9bf69e56eaced4894eb8a9797e107fdaff7f1e70ad1b1dbfd5d914': ('bindingdb_patents_7d94da45139426b1', SELECTED),\n"
ENTRY = f"    '{NEW}': ('{PID}', SELECTED),\n"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def proposal():
    raw = SOURCE.read_bytes()
    if sha(raw) != BASE:
        raise ValueError('Frozen base drift')
    before = raw.decode()
    if before.count(ANCHOR) != 1:
        raise ValueError('Insertion anchor mismatch')
    after = before.replace(ANCHOR, ANCHOR + ENTRY)
    expected = ''.join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile='a/bindingdb_campaigns/src/publish_candidate_additions.py',
        tofile='b/bindingdb_campaigns/src/publish_candidate_additions.py'))
    if PATCH.read_text() != expected:
        raise ValueError('Unreviewed patch delta')
    return before, after


def module(source, path):
    obj = types.ModuleType('isolated_publisher')
    obj.__file__ = str(path)
    exec(compile(source, str(path), 'exec'), obj.__dict__)
    return obj


class DownstreamReached(Exception):
    pass


class AllowlistPatchTests(unittest.TestCase):
    def setUp(self):
        self.before, self.after = proposal()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.mod = module(self.after, self.root / 'publisher.py')
        self.old = module(self.before, self.root / 'old_publisher.py')
        self.manifest = MANIFEST.read_bytes()
        self.assertEqual(sha(self.manifest), NEW)

    def fixture(self, data, expected=None):
        directory = 'bindingdb_campaigns/staging/selected_candidate_retry/fixture'
        path = self.root / directory
        path.mkdir(parents=True, exist_ok=True)
        (path / 'pins.json').write_bytes(data)
        return {'directory': directory, 'pins_sha256': expected or sha(data)}

    def reaches_downstream(self, mod, row):
        with mock.patch.object(mod, 'load_module', side_effect=DownstreamReached) as loader:
            with self.assertRaises(DownstreamReached):
                mod.stage_check(self.root, row, {})
            loader.assert_called_once()

    def test_exact_delta_is_only_one_allowlist_entry(self):
        self.assertEqual(sha(self.after.encode()), PROPOSED)
        a, b = ast.parse(self.before), ast.parse(self.after)
        def without_allowed(tree):
            return ast.dump(ast.Module(body=[n for n in tree.body if not (
                isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ALLOWED' for t in n.targets))], type_ignores=[]))
        self.assertEqual(without_allowed(a), without_allowed(b))
        self.assertEqual(self.mod.ALLOWED, {**self.old.ALLOWED, NEW: (PID, self.mod.SELECTED)})
        self.assertEqual(len(self.old.ALLOWED), 4)
        self.assertEqual(len(self.mod.ALLOWED), 5)
        self.assertEqual(self.mod.CODE, self.old.CODE)

    def test_new_exact_manifest_reaches_downstream_checks(self):
        self.reaches_downstream(self.mod, self.fixture(self.manifest))

    def test_base_still_rejects_new_manifest(self):
        with self.assertRaisesRegex(self.old.PublicationError, 'Unreviewed candidate'):
            self.old.stage_check(self.root, self.fixture(self.manifest), {})

    def test_previous_four_exact_manifests_still_reach_downstream(self):
        for name in OLD_MANIFESTS:
            with self.subTest(name=name):
                data = (CAMPAIGN / 'src' / name).read_bytes()
                self.assertIn(sha(data), self.old.ALLOWED)
                self.reaches_downstream(self.mod, self.fixture(data))

    def test_modified_bytes_with_old_expected_hash_rejected_before_helper(self):
        row = self.fixture(self.manifest + b' ', NEW)
        with mock.patch.object(self.mod, 'load_module') as loader:
            with self.assertRaisesRegex(self.mod.PublicationError, 'Pin drift'):
                self.mod.stage_check(self.root, row, {})
            loader.assert_not_called()

    def test_modified_manifest_with_recomputed_hash_is_not_allowlisted(self):
        obj = json.loads(self.manifest)
        obj['candidate']['node_count'] += 1
        data = json.dumps(obj).encode()
        with mock.patch.object(self.mod, 'load_module') as loader:
            with self.assertRaisesRegex(self.mod.PublicationError, 'Unreviewed candidate'):
                self.mod.stage_check(self.root, self.fixture(data), {})
            loader.assert_not_called()

    def test_unknown_manifest_is_rejected_before_helper(self):
        data = json.dumps({'pool_id': PID, 'producers': {'script': self.mod.SELECTED}}).encode()
        with mock.patch.object(self.mod, 'load_module') as loader:
            with self.assertRaisesRegex(self.mod.PublicationError, 'Unreviewed candidate'):
                self.mod.stage_check(self.root, self.fixture(data), {})
            loader.assert_not_called()

    def test_pool_and_helper_pair_guard_remains_exact(self):
        row = self.fixture(self.manifest)
        for changes in ({'pool_id': 'bindingdb_patents_wrong'}, {'producers': {'script': self.mod.SINGLE}}):
            obj = json.loads(self.manifest); obj.update(changes)
            with mock.patch.object(self.mod, 'read', return_value=(obj, NEW)):
                with self.assertRaisesRegex(self.mod.PublicationError, 'Unreviewed candidate'):
                    self.mod.stage_check(self.root, row, {})

    def test_allowed_manifest_alone_is_not_a_successful_stage(self):
        row = self.fixture(self.manifest)
        helper = types.SimpleNamespace(STAGING='bindingdb_campaigns/staging/selected_candidate_retry',
                                       load_pins=mock.Mock(), verify=mock.Mock(), context=mock.Mock(return_value={}))
        with mock.patch.object(self.mod, 'load_module', return_value=helper):
            with self.assertRaisesRegex(self.mod.PublicationError, 'Incomplete successful stage'):
                self.mod.stage_check(self.root, row, {})
        helper.load_pins.assert_called_once(); helper.verify.assert_called_once(); helper.context.assert_called_once()
        self.assertEqual(sorted(p.name for p in (self.root / row['directory']).iterdir()), ['pins.json'])

    def test_downstream_pin_failure_is_not_bypassed(self):
        row = self.fixture(self.manifest)
        helper = types.SimpleNamespace(STAGING='bindingdb_campaigns/staging/selected_candidate_retry',
                                       load_pins=mock.Mock(), verify=mock.Mock(side_effect=ValueError('fixture source drift')),
                                       context=mock.Mock())
        with mock.patch.object(self.mod, 'load_module', return_value=helper):
            with self.assertRaisesRegex(ValueError, 'fixture source drift'):
                self.mod.stage_check(self.root, row, {})
        helper.context.assert_not_called()

    def test_frozen_publisher_and_manifest_unchanged(self):
        self.assertEqual(sha(SOURCE.read_bytes()), BASE)
        self.assertEqual(sha(MANIFEST.read_bytes()), NEW)


if __name__ == '__main__':
    unittest.main(verbosity=2)
