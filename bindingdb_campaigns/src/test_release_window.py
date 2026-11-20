"""Small temporary fixtures only; never scan live BindingDB artifacts."""
import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location('release_window', Path(__file__).with_name('release_window.py'))
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / 'bindingdb_campaigns'
        self.root.mkdir()
        self.put('src/release_window.py', Path(m.__file__).read_text())
        self.put('data/pools/a.json', {})
        self.put('data/curated_pools/b.json', {})
        self.put('reports/pool_builds/a.json', {'environments': []})
        self.put('environments/a.json', {})
        self.put('audits/chemistry/full/a.validation.json', {'passed': False})
        self.put('reports/catalog.json', {'evidence': [{'file': 'audits/evidence/approval.json'}],
                                         'holds': [{'evidence': 'audits/evidence/hold.json'}],
                                         'families': [{'evidence_file': 'audits/evidence/family.json'}]})
        self.put('audits/evidence/approval.json', {
            'approved_reports': [{'file': 'audits/evidence/supplement.json'}],
            'integration_review': {'test_evidence': {'file': 'audits/evidence/tests.json'}}})
        self.put('audits/evidence/supplement.json', {'archives': {'baseline': 'audits/evidence/frozen.py.txt'},
                                                   'baseline_audit': 'audits/chemistry/full/a.validation.json'})
        self.put('audits/evidence/tests.json', {})
        self.put('audits/evidence/frozen.py.txt', '# archived function')
        self.put('audits/evidence/hold.json', {'source_hold_release': {'full_audit_evidence': 'audits/evidence/full.json'}})
        self.put('audits/evidence/full.json', {})
        self.put('audits/evidence/family.json', {'relationships': [{'primary_source_file': 'audits/evidence/patent.pdf'}]})
        self.put('audits/evidence/patent.pdf', 'fixture PDF bytes')
        self.scope = {'schema': m.SCOPE_SCHEMA, 'reference_policy': m.POLICY,
                      'collections': [{'name': prefix.replace('/', '_'), 'glob': prefix + '*.json', 'min_files': 1}
                                      for prefix in m.PROTECTED],
                      'required': ['src/release_window.py','src/scope.json','reports/catalog.json'],
                      'external_files': [],
                      'utility_outputs': ['reports/window/before.json','reports/window/after.json','reports/window/comparison.json'],
                      'generated_outputs': ['audits/chemistry/audit_release_integrity.json'],
                      'reference_exclusions': [], 'limitations': ['fixture scope only']}
        self.save_scope()

    def put(self, name, value):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value) if isinstance(value, (dict,list)) else value)
        return p

    def save_scope(self):
        self.put('src/scope.json', self.scope)

    def snap(self, when):
        return m.snapshot(self.root, 'src/scope.json', f'reports/window/{when}.json')

    def receipt(self):
        self.put('audits/chemistry/audit_release_integrity.json', {'passed': True, 'time': 123})

    def test_stable_transitive_closure_and_generated_receipt(self):
        before = self.snap('before')
        self.receipt()
        after = self.snap('after')
        result = m.compare(before, after)
        self.assertTrue(result['stable'])
        self.assertFalse(result['scientific_admission_performed'])
        for p in ['audits/evidence/tests.json','audits/evidence/frozen.py.txt','audits/evidence/patent.pdf','audits/evidence/full.json']:
            self.assertIn(p, after['files'])
        self.assertIn('audits/chemistry/audit_release_integrity.json', result['generated_release_outputs_final'])
        self.assertFalse(json.loads((self.root/'audits/chemistry/full/a.validation.json').read_text())['passed'])

    def test_changed_file(self):
        before = self.snap('before'); self.receipt()
        self.put('audits/evidence/patent.pdf', 'different evidence')
        result = m.compare(before, self.snap('after'))
        self.assertFalse(result['stable'])
        self.assertEqual(result['changed_files'], ['audits/evidence/patent.pdf'])

    def test_added_file(self):
        before = self.snap('before'); self.receipt()
        self.put('data/pools/new.json', {})
        result = m.compare(before, self.snap('after'))
        self.assertFalse(result['stable'])
        self.assertEqual(result['added_files'], ['data/pools/new.json'])

    def test_removed_file(self):
        self.put('data/pools/extra.json', {})
        before = self.snap('before'); self.receipt()
        (self.root/'data/pools/extra.json').unlink()
        result = m.compare(before, self.snap('after'))
        self.assertFalse(result['stable'])
        self.assertEqual(result['removed_files'], ['data/pools/extra.json'])

    def test_unknown_extension_explicit_file_is_not_silently_ignored(self):
        self.put('audits/evidence/tests.json', {'file':'missing.custom'})
        with self.assertRaisesRegex(m.StabilityError, 'missing required'):
            self.snap('before')

    def test_missing_required_dependency(self):
        (self.root/'audits/evidence/tests.json').unlink()
        with self.assertRaisesRegex(m.StabilityError, 'missing required'):
            self.snap('before')
        self.assertFalse((self.root/'reports/window/before.json').exists())

    def test_missing_required_anchor(self):
        (self.root/'reports/catalog.json').unlink()
        with self.assertRaisesRegex(m.StabilityError, 'missing required'):
            self.snap('before')

    def test_self_output_exclusion_predeclared(self):
        self.scope['collections'].append({'name':'window','glob':'reports/window/*.json','min_files':0})
        self.save_scope()
        before = self.snap('before'); self.receipt()
        after = self.snap('after')
        self.assertNotIn('reports/window/before.json', after['files'])
        self.assertTrue(m.compare(before, after)['stable'])

    def test_undeclared_self_output_fails(self):
        with self.assertRaisesRegex(m.StabilityError, 'predeclared'):
            m.snapshot(self.root,'src/scope.json','reports/random.json')

    def test_scope_cannot_hide_protected_or_required_file(self):
        for bad in ['data/pools/a.json','reports/catalog.json']:
            s = copy.deepcopy(self.scope); s['utility_outputs'].append(bad)
            with self.assertRaises(m.StabilityError): m.validate_scope(s)

    def test_only_exact_generated_receipt_allowed(self):
        s = copy.deepcopy(self.scope); s['generated_outputs']=['reports/*.json']
        with self.assertRaises(m.StabilityError): m.validate_scope(s)

    def test_reference_cannot_alias_generated_output(self):
        self.put('audits/evidence/tests.json', {'file':'audits/chemistry/audit_release_integrity.json'})
        self.receipt()
        with self.assertRaisesRegex(m.StabilityError, 'conflicts'):
            self.snap('before')

    def test_missing_final_receipt_fails_compare(self):
        before = self.snap('before'); after = self.snap('after')
        with self.assertRaisesRegex(m.StabilityError, 'missing generated final'):
            m.compare(before,after)

    def test_malformed_snapshot_fields_and_digest(self):
        before = self.snap('before')
        for field, value in [('schema','other'), ('files',{}),('scope_sha256','x'),('stability_scope_only',False)]:
            bad = copy.deepcopy(before); bad[field]=value
            with self.assertRaises(m.StabilityError): m.validate_snapshot(bad)
        bad = copy.deepcopy(before); bad['files']['../escape']={'sha256':'0'*64,'bytes':1}
        with self.assertRaises(m.StabilityError): m.validate_snapshot(bad)

    def test_incompatible_scope(self):
        before = self.snap('before'); self.receipt()
        self.scope['limitations'].append('changed scope'); self.save_scope()
        after = self.snap('after')
        with self.assertRaisesRegex(m.StabilityError, 'incompatible'):
            m.compare(before, after)

    def test_duplicate_json_keys(self):
        self.put('audits/evidence/tests.json', '{"file":"one", "file":"two"}')
        with self.assertRaisesRegex(m.StabilityError, 'duplicate JSON'):
            self.snap('before')

    def test_path_escape_and_symlink_escape(self):
        outside = Path(self.tmp.name).resolve()/'outside.json'; outside.write_text('{}')
        self.put('audits/evidence/tests.json', {'file':str(outside)})
        with self.assertRaisesRegex(m.StabilityError, 'escapes'):
            self.snap('before')
        self.put('audits/evidence/tests.json', {'file':'audits/evidence/link.json'})
        (self.root/'audits/evidence/link.json').symlink_to(outside)
        with self.assertRaisesRegex(m.StabilityError, 'symlink'):
            self.snap('before')

    def test_exact_external_allowlist(self):
        ext = Path(self.tmp.name).resolve()/'pilot/medchem_env/runtime.py'; ext.parent.mkdir(parents=True); ext.write_text('# runtime')
        self.scope['external_files']=['../pilot/medchem_env/runtime.py']; self.save_scope()
        self.put('audits/evidence/tests.json',{'file':'../pilot/medchem_env/runtime.py'})
        self.assertIn('../pilot/medchem_env/runtime.py',self.snap('before')['files'])

    def test_archived_original_location_uses_archive(self):
        self.put('audits/evidence/tests.json', {'reports/retired/missing.json': {'archived_file':'audits/evidence/frozen.py.txt','sha256':'old'}})
        self.assertIn('audits/evidence/frozen.py.txt',self.snap('before')['files'])

    def test_execution_records_wrapper_is_byte_only_without_terminal_claim(self):
        records={
            'main':'reports/main.json',
            'recovery_state':'reports/recovery.json',
            'recovery_events':'reports/recovery.jsonl',
            'scoped':'audits/scoped.json',
            'broad':'audits/broad.json'}
        self.put('audits/evidence/tests.json', {'archives':records,
            'purpose':'Selected for later quiescent capture; no current terminal claim.'})
        for path in records.values():
            self.put(path, {'status':'running','inputs':['data/pools/retired-and-absent.json']})
        snap=self.snap('before')
        self.assertTrue(set(records.values()) <= set(snap['files']))
        self.assertNotIn('data/pools/retired-and-absent.json',snap['files'])
        for link in snap['dependencies']:
            if link['resolved'] in records.values(): self.assertTrue(link['archival'])

    def test_retirement_entry_binds_archive_not_missing_original(self):
        self.put('audits/evidence/tests.json', {'entries':[{
            'file':'audits/chemistry/full/retired.validation.json',
            'archive_destination':'retired/p2x7/audits/chemistry/full/retired.validation.json',
            'sha256':'historical'}]})
        self.put('retired/p2x7/audits/chemistry/full/retired.validation.json', {'file':'environments/retired_missing.json'})
        snap=self.snap('before')
        row=next(x for x in snap['dependencies'] if x['historical_original']=='audits/chemistry/full/retired.validation.json')
        self.assertTrue(row['archival'])
        self.assertIn(row['resolved'],snap['files'])
        self.assertNotIn('environments/retired_missing.json',snap['files'])

    def test_evidence_directory_cannot_overlap_future_self_output(self):
        self.put('audits/evidence/tests.json', {'backup_directory':'reports/window'})
        (self.root/'reports/window').mkdir(parents=True)
        with self.assertRaisesRegex(m.StabilityError,'overlaps an output'):
            self.snap('before')

    def test_missing_archive_is_not_exempted(self):
        self.put('audits/evidence/tests.json', {'file':'retired-original.json','archive_destination':'retired/missing.json'})
        with self.assertRaisesRegex(m.StabilityError,'missing required'):
            self.snap('before')

    def test_backup_directory_member_set_is_stable_scope(self):
        self.put('audits/evidence/tests.json', {'backup_directory':'data/backups/a'})
        self.put('data/backups/a/original.json', {'input_file':'data/pools/obsolete.json'})
        before=self.snap('before'); self.receipt()
        self.put('data/backups/a/added.txt','extra')
        after=self.snap('after')
        self.assertIn('data/backups/a/original.json',before['files'])
        result=m.compare(before,after)
        self.assertFalse(result['stable'])
        self.assertIn('dependency_directories',result['changed_reference_or_inventory_sections'])

    def test_declared_raw_reference_exclusion_is_visible(self):
        self.scope['reference_exclusions']=[{'document':'data/pools/*.json','pointer':'*/source_file','value':'*','reason':'raw provenance only'}]
        self.save_scope(); self.put('data/pools/a.json',{'record':{'source_file':'archive.zip'}})
        snap=self.snap('before')
        self.assertEqual(snap['excluded_references'][0]['reference'],'archive.zip')

    def test_no_overwrite(self):
        self.snap('before')
        with self.assertRaisesRegex(m.StabilityError,'overwrite'):
            self.snap('before')

    def documentation_case(self):
        rule={'document':'audits/patent/recovered/P2X3-largest-original-drawing-spotcheck.json',
              'pointer':'/primary_sources/skill',
              'value':'/Users/linair23/.codex/plugins/cache/openai-primary-runtime/pdf/26.1020.11618/skills/pdf/SKILL.md',
              'reason':'Exact methodology documentation only',
              'disposition':'external_documentation_only'}
        self.scope['reference_exclusions'].append(rule)
        self.save_scope()
        self.put('audits/evidence/tests.json', {'file':rule['document']})
        self.put(rule['document'], {'primary_sources':{'skill':rule['value']}})
        return rule

    def test_exact_external_documentation_disposition_is_recorded(self):
        rule=self.documentation_case()
        snap=self.snap('before')
        self.assertEqual(snap['excluded_references'],[{'document':rule['document'],
            'pointer':rule['pointer'],'reference':rule['value'],'rule':0}])
        self.assertNotIn(rule['value'],snap['files'])
        self.assertIn(rule['document'],snap['files'])

    def test_external_documentation_neighbor_pointer_rejected(self):
        rule=self.documentation_case()
        self.put(rule['document'], {'primary_sources':{'neighbor_skill':rule['value']}})
        with self.assertRaisesRegex(m.StabilityError,'escapes scope'):
            self.snap('before')

    def test_external_documentation_neighbor_document_rejected(self):
        rule=self.documentation_case()
        self.put('audits/evidence/tests.json', {'primary_sources':{'skill':rule['value']}})
        with self.assertRaisesRegex(m.StabilityError,'escapes scope'):
            self.snap('before')

    def test_external_documentation_neighbor_value_rejected(self):
        rule=self.documentation_case()
        for value in (rule['value']+'.neighbor',rule['value'].replace('/SKILL.md','/../pdf/SKILL.md')):
            self.put(rule['document'],{'primary_sources':{'skill':value}})
            with self.assertRaises(m.StabilityError): self.snap('before')

    def test_documentation_disposition_must_be_exact_and_nontraversing(self):
        rule=self.documentation_case()
        for key,value in [('document','audits/*.json'),('pointer','/primary_sources/*'),
                          ('value','/external/*/SKILL.md'),('value','/external/../SKILL.md')]:
            bad=copy.deepcopy(self.scope)
            bad['reference_exclusions'][0][key]=value
            with self.assertRaises(m.StabilityError): m.validate_scope(bad)

    def test_hardlink_output_alias_rejected(self):
        receipt=self.root/'audits/chemistry/audit_release_integrity.json'
        os.link(self.root/'reports/catalog.json',receipt)
        with self.assertRaisesRegex(m.StabilityError,'aliases stable'):
            self.snap('before')

    def test_exclusion_cannot_hide_path_escape(self):
        self.scope['reference_exclusions']=[{'document':'*','pointer':'*','value':'*','reason':'fixture'}]
        self.save_scope()
        self.put('data/pools/a.json', {'file':'../../escape.json'})
        with self.assertRaisesRegex(m.StabilityError,'escaping dependency'):
            self.snap('before')

    def test_external_outside_allowlist_rejected(self):
        self.put('audits/evidence/tests.json',{'file':'../pilot/medchem_env/not_allowed.py'})
        with self.assertRaises(m.StabilityError): self.snap('before')

    def test_cli_success_and_mismatch_exit(self):
        script=str(self.root/'src/release_window.py')
        common=[sys.executable,script]
        for when in ('before','after'):
            if when=='after': self.receipt()
            result=subprocess.run(common+['snapshot','--root',str(self.root),'--scope','src/scope.json','--output',f'reports/window/{when}.json'],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
        args=['compare','--before',str(self.root/'reports/window/before.json'),'--after',str(self.root/'reports/window/after.json'),'--output',str(self.root/'reports/window/comparison.json')]
        result=subprocess.run(common+args,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        receipt=json.loads((self.root/'reports/window/comparison.json').read_text())
        self.assertEqual(receipt['after_snapshot']['sha256'],m.digest((self.root/'reports/window/after.json').read_bytes()))
        (self.root/'reports/window/comparison.json').unlink()
        after=json.loads((self.root/'reports/window/after.json').read_text())
        after['files']['audits/evidence/patent.pdf']['sha256']='0'*64
        self.put('reports/window/after.json',after)
        result=subprocess.run(common+args,capture_output=True,text=True)
        self.assertEqual(result.returncode,1,result.stderr)
        self.assertFalse(json.loads((self.root/'reports/window/comparison.json').read_text())['stable'])

    def test_mid_read_race_detected(self):
        real=m.read_stable; called=False
        def racing(path, **kw):
            nonlocal called
            result=real(path,**kw)
            if path == self.root/'audits/evidence/patent.pdf' and not called:
                called=True; path.write_text('replacement after read')
            return result
        with mock.patch.object(m,'read_stable',side_effect=racing):
            with self.assertRaisesRegex(m.StabilityError,'changed across snapshot'):
                self.snap('before')

    def test_inventory_added_during_second_hash_pass(self):
        real=m.read_stable; reads=0
        def racing(path, **kw):
            nonlocal reads
            result=real(path,**kw)
            if path == self.root/'audits/evidence/patent.pdf':
                reads+=1
                if reads == 2: self.put('data/pools/raced.json',{})
            return result
        with mock.patch.object(m,'read_stable',side_effect=racing):
            with self.assertRaisesRegex(m.StabilityError,'inventory changed'):
                self.snap('before')


if __name__=='__main__':
    unittest.main()
