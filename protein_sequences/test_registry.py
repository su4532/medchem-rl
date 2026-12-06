import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import registry


class RegistryTests(unittest.TestCase):
    def fixture(self, root, status='verified_assay_construct'):
        sid=registry.sequence_id('ACDE')
        for filename,value in {
            'overrides.json':{},
            'sequences.json':{sid:dict(sequence='ACDE',length=4,sha256=sid.split(':')[1])},
            'assignments.json':{'a':dict(status=status,selected_sequence_ids=[sid],target='Test',organism='Human',
                                       public_scope='Verified test construct',issues=[],resolution={})},
        }.items():registry.write(root/filename,value)
        (root/'environments.jsonl').write_text(json.dumps(dict(environment_id='env',input_sha256='frozen-hash',assignment_id='a'))+'\n')

    def test_exact_version_and_sequence_are_required(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            with patch.object(registry,'HERE',root):
                self.assertEqual(registry.resolve('env','frozen-hash')['chains'][0]['amino_acid_sequence'],'ACDE')
                with self.assertRaisesRegex(ValueError,'exact-hash'):registry.resolve('env','different-hash')
                with self.assertRaisesRegex(ValueError,'exact-hash'):registry.resolve('env',None)

    def test_unreviewed_recorded_chain_is_not_exported(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,'recorded_chain_unverified_construct')
            with patch.object(registry,'HERE',root):
                with self.assertRaisesRegex(ValueError,'needs review'):registry.resolve('env','frozen-hash')

    def test_user_exclusion_rejects_even_an_existing_selected_sequence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,'excluded_by_user')
            value=registry.read(root/'assignments.json')
            value['a']['resolution']={'decision':'Exclude this ambiguous construct.'}
            registry.write(root/'assignments.json',value)
            with patch.object(registry,'HERE',root):
                with self.assertRaisesRegex(ValueError,'excluded from future'):
                    registry.resolve('env','frozen-hash')

    def test_user_reference_choice_keeps_uncertainty_in_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,'resolved_by_user')
            value=registry.read(root/'assignments.json')
            value['a']['issues']=['Exact assay construct is unverified.']
            value['a']['public_scope']='Researcher-selected full-length reference; assay boundaries unverified.'
            registry.write(root/'assignments.json',value)
            with patch.object(registry,'HERE',root):
                receipt=registry.resolve('env','frozen-hash')
                self.assertIn('unverified',receipt['public_scope'])
                self.assertEqual(receipt['issues'],['Exact assay construct is unverified.'])

    def test_modified_sequence_fails_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            values=registry.read(root/'sequences.json');next(iter(values.values()))['sequence']='ACDF';registry.write(root/'sequences.json',values)
            with patch.object(registry,'HERE',root):
                with self.assertRaisesRegex(ValueError,'checksum'):registry.resolve('env','frozen-hash')

    def test_explicit_scenario_only_context_exports_no_sequences(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,'resolved_scenario_only')
            values=registry.read(root/'assignments.json')
            values['a'].update(context_mode='scenario_only',selected_sequence_ids=[],
                               assay_scenario='Inhibit p38-dependent MK2 activation; direct binder unassigned.')
            registry.write(root/'assignments.json',values)
            with patch.object(registry,'HERE',root):
                receipt=registry.resolve('env','frozen-hash')
                self.assertEqual(receipt['context_mode'],'scenario_only')
                self.assertEqual(receipt['chains'],[])
                self.assertEqual(receipt['assay_scenario'],values['a']['assay_scenario'])
                self.assertNotIn('amino_acid_sequence',registry.canonical(receipt))

    def test_scenario_only_status_cannot_export_selected_sequences(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,'resolved_scenario_only')
            values=registry.read(root/'assignments.json')
            values['a'].update(context_mode='scenario_only',assay_scenario='Test scenario.')
            registry.write(root/'assignments.json',values)
            with patch.object(registry,'HERE',root):
                with self.assertRaisesRegex(ValueError,'Invalid scenario-only'):
                    registry.resolve('env','frozen-hash')

    def test_empty_sequences_do_not_implicitly_create_scenario_exception(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,'resolved_by_user')
            values=registry.read(root/'assignments.json')
            values['a'].update(selected_sequence_ids=[],assay_scenario='Unapproved fallback.')
            registry.write(root/'assignments.json',values)
            with patch.object(registry,'HERE',root):
                with self.assertRaisesRegex(ValueError,'needs review'):
                    registry.resolve('env','frozen-hash')

    def test_multiple_chains_and_construct_mismatch_are_flagged(self):
        _,issues=registry.classify(dict(target='Kinase [3-8]',organism='Human',target_sequences=['ACDE','FGHI']))
        self.assertIn('multiple_recorded_chains_require_assignment_and_stoichiometry_review',issues)
        self.assertIn('recorded_sequence_length_disagrees_with_named_construct',issues)

    def test_unknown_residues_are_flagged(self):
        _,issues=registry.classify(dict(target='Test',organism='Human',target_sequences=['ACDX']))
        self.assertIn('chain_1_invalid_or_ambiguous_residues',issues)


if __name__=='__main__':unittest.main()
