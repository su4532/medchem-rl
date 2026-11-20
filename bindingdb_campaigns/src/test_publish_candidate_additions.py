"""Temporary fixtures and stub stage/audit receipts only; no chemistry or audits."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import unittest
from unittest import mock

import publish_candidate_additions as m
import stage_candidate_retry as single
import stage_selected_candidate_retry as selected
from test_stage_candidate_retry import Fixture as BaseFixture


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.f=BaseFixture();self.addCleanup(self.f.temp.cleanup);self.root=self.f.root
        actual=Path(__file__).resolve().parents[2]
        for name in m.CODE:
            self.f.write(name,(actual/name).read_bytes())
        self.f.write(m.SELF,Path(m.__file__).read_bytes())
        self.f.report['source_rows']=len(self.f.rows)
        self.f.old_obj['metadata'].update(source_pool_id=self.f.pid,source_metadata=copy.deepcopy(self.f.pool['metadata']),builder_version=m.VERSION)
        self.f.old_obj['starts']=['n1']
        self.f.report['unrepresented_normalized_nodes']=[{'node_id':'n3','source_ids':['r3']},{'node_id':'n4','source_ids':['r4']}]
        self.f.persist()
        for name in [m.C+'audits/chemistry/broad-audit-queue.lock',m.C+'reports/alignment_recovery_queue.lock']:
            self.f.write(name,b'')
        (self.root/(m.C+'audits/chemistry/full')).mkdir(parents=True,exist_ok=True)
        self.allowed={}
        patch=mock.patch.object(m,'ALLOWED',self.allowed);patch.start();self.addCleanup(patch.stop)
        self.stages=[];self.new_envs={}
        self.acceptance_file=m.BASE+'acceptance.json'
        self.f.write(m.BASE+'review.json',{'verdict':'PASS','fixture_only':True})
        self.review={'file':m.BASE+'review.json','sha256':m.sha((self.root/(m.BASE+'review.json')).read_bytes())}

    def make_two(self):
        for i in (5,6):
            row={'id':'r'+str(i),'source_compound_id':str(i),'endpoint':'Ki','value':i,'unit':'nM','relation':'=','exact':True}
            self.f.rows.append(row);self.f.nodes.append({'id':'n'+str(i),'smiles':'C'*i,'source_ids':[row['id']],
                'measurement':{'p_activity':9-i/10,'endpoint':'Ki','original_unit':'nM','source_records':[row]}})
        self.f.edges.append({'source':'n5','target':'n6','edit':{'kind':'substitution','witnesses':[{'shared_core':'C'}]}})
        second=copy.deepcopy(self.f.failure);second.update(component=1,core_smarts='[#7]')
        attempt=copy.deepcopy(self.f.attempt);attempt.update(component=1,core_smarts='[#7]',nodes=2,proposal={'core_smarts':'[#7]','core_atoms':1})
        self.f.report['computational_failures'].append(second);self.f.report['series_attempts'].append(attempt)
        self.f.report['normalization'][0].update(valid_measured_nodes=6,local_edges=3)
        self.f.report['unrepresented_normalized_nodes'] += [{'node_id':'n5','source_ids':['r5']},{'node_id':'n6','source_ids':['r6']}]
        self.f.report['source_rows']=6;self.f.persist()

    def make_stage(self, index=0, multi=False, zero=False):
        helper=selected if multi else single; script=m.SELECTED if multi else m.SINGLE
        p=copy.deepcopy(self.f.pins);p['schema']=helper.SCHEMA;p['producers']['script']=script
        failure=copy.deepcopy(self.f.report['computational_failures'][index]);ids=['n1','n2','n3'] if index==0 else ['n5','n6']
        local=helper.subgraph(self.f.graph,ids)
        p['candidate']={'failure':failure,'prior_attempt':copy.deepcopy(self.f.report['series_attempts'][index]),'node_ids':ids,
            'node_count':len(ids),'edge_count':len(local['edges']),'sorted_node_ids_sha256':helper.sha(json.dumps(ids).encode()),
            'raw_edges_sha256':helper.digest(local['edges'])}
        if multi:p['failure_set']=copy.deepcopy(self.f.report['computational_failures']);p['candidate']['failure_index']=index
        p['files'][script]={'sha256':m.sha((self.root/script).read_bytes()),'bytes':(self.root/script).stat().st_size}
        pp=self.root/(m.C+f'src/pins-{index}.json');pp.write_bytes(helper.encoded(p));ph=helper.sha(pp.read_bytes())
        self.allowed[ph]=(self.f.pid,script);stage_rel=helper.STAGING+'/stage-'+str(index)
        def worker(cmd,stage):
            (stage/'worker.log').write_bytes(b'stub worker only\n')
            filtered=helper.subgraph(self.f.graph,[] if zero else ids)
            for e in filtered['edges']:e['series_edit']={'kind':'one_fixed_scaffold_R_group_changed'}
            filtered['series_audit']={'core_smarts':failure['core_smarts'],'candidate_nodes':len(ids),'candidate_edges':len(local['edges']),
                'node_exclusions':[{'node_id':nid,'reason':'fixture'} for nid in ids] if zero else [],'edge_rejection_counts':{}}
            helper.write_new(stage,'filtered_candidate.json',filtered);entries=[]
            if not zero:
                eid=self.f.pid+'__'+helper.sha(json.dumps(['unspecified',failure['core_smarts'],ids],separators=(',',':')).encode())[:12]
                env={'environment_id':eid,'nodes':filtered['nodes'],'edges':filtered['edges'],'starts':[ids[0]],
                     'metadata':{'source_pool_id':self.f.pid,'source_metadata':copy.deepcopy(self.f.pool['metadata']),'builder_version':m.VERSION}}
                summary={'environment_id':eid,'file':'environments/'+eid+'.json','nodes':len(ids),'edges':len(filtered['edges']),'source_series':'unspecified'}
                helper.write_new(stage,summary['file'],env);entries.append(summary);self.new_envs[eid]=stage_rel+'/'+summary['file']
            files={'filtered_candidate.json':helper.sha((stage/'filtered_candidate.json').read_bytes())}
            files.update({s['file']:helper.sha((stage/s['file']).read_bytes()) for s in entries})
            helper.write_new(stage,'worker_result.json',{'status':'success','method':helper.METHOD,'pins_sha256':ph,'environments':entries,'files':files})
            return {'status':'exited','returncode':0,'pid':12345}
        helper.stage_retry(self.root,pp,ph,stage_rel,runner=worker)
        row={'directory':stage_rel,'pins_sha256':ph,'proposal_sha256':m.sha((self.root/stage_rel/'report_proposal.json').read_bytes()),
             'completion_sha256':m.sha((self.root/stage_rel/'completion.json').read_bytes())}
        self.stages.append(row);return row

    def audit(self,eid,env_file,canonical=False):
        env=json.loads((self.root/env_file).read_bytes());n=len(env['nodes']);e=len(env['edges'])
        value={'environment':str((self.root/env_file).resolve()),'environment_id':eid,'sha256':m.sha((self.root/env_file).read_bytes()),
               'validator_sha256':m.CODE[m.VALIDATOR],'passed':True}
        counts={'chemistry':{'nodes_checked':n,'R_group_assemblies_checked':n,'edges_checked':e,'connected_components':1},
            'measurements':{'nodes_checked':n,'raw_records_checked':sum(len(v['measurement']['source_records']) for v in env['nodes'])},
            'runtime':{'successful_steps':n-1,'observations_checked':n,'public_edge_directions_checked':e,'declared_starts_reach_all_nodes':len(env['starts']),
                       'private_label_invariance_checks':1,'budget_scenarios_checked':3}}
        for k in counts:value[k]={'passed':True,'errors':[],'counts':counts[k]}
        name=(m.C+'audits/chemistry/full/' if canonical else m.BASE+'isolated-audits/')+eid+'.validation.json'
        self.f.write(name,value);return {'environment_file':env_file,'file':name,'sha256':m.sha((self.root/name).read_bytes())}

    def acceptance(self,canonical_old=False):
        audits={self.f.old_eid:self.audit(self.f.old_eid,m.C+self.f.old_summary['file'],canonical_old)}
        audits.update({eid:self.audit(eid,name) for eid,name in self.new_envs.items()})
        selected_failures=[]
        for row in self.stages:
            p=json.loads((self.root/row['directory']/'pins.json').read_bytes());selected_failures.append(m.signature(p['candidate']['failure']))
        a={'schema':'candidate-stage-acceptance/v1','status':'approved_for_reconciliation','stages':self.stages,
           'audits':audits,'resolved_failure_sha256':sorted(selected_failures),'review_evidence':[self.review]}
        self.f.write(self.acceptance_file,a);self.ah=m.sha((self.root/self.acceptance_file).read_bytes());return a

    def plan(self):return m.reconcile(self.root,self.acceptance_file,self.ah)

    def prepared(self,tx=None):
        tx=self.plan() if tx is None else tx
        self.txfile=m.BASE+'plans/fixture.json';self.f.write(self.txfile,m.encoded(tx));self.th=m.sha((self.root/self.txfile).read_bytes())
        approval={'schema':'candidate-publication-approval/v1','status':'approved_for_exact_transaction','transaction_sha256':self.th,
            'publisher_sha256':m.sha((self.root/m.SELF).read_bytes()),'review_evidence':[self.review],
            'prior_processes':[{'pid':10+i,'role':role,'started':'fixture','command':'fixture'} for i,role in enumerate(['main','recovery','scoped','broad_coordinator'])]
            +[{'pid':14,'parent_pid':10,'role':'producer_child','started':'fixture','command':'python -c multiprocessing.spawn'}],
            'process_inventory':{'all_known_children_included':True,'known_child_pids':[14]}}
        self.apfile=m.BASE+'approval.json';self.f.write(self.apfile,approval);self.aph=m.sha((self.root/self.apfile).read_bytes());return tx

    def publish(self,**kw):return m.publish(self.root,self.txfile,self.th,self.apfile,self.aph,snapshot=kw.pop('snapshot',lambda:{}),**kw)

    def production(self):
        return {str(p.relative_to(self.root)):p.read_bytes() for p in self.root.rglob('*') if p.is_file() and not p.is_relative_to(self.root/(m.C+'staging'))}

    def test_reconcile_is_read_only_and_preserves_failures_and_old_prefix(self):
        self.make_stage();self.acceptance();before=self.production();tx=self.plan()
        self.assertEqual(before,self.production());after=tx['report_after']
        self.assertEqual(after['environments'][0],self.f.old_summary);self.assertEqual(after['alignment_recovery'],self.f.report['alignment_recovery'])
        self.assertEqual(after['series_attempts'][0],self.f.attempt);self.assertEqual(after['computational_failures'],[])
        self.assertEqual(after['candidate_publication']['original_failure_set'],self.f.report['computational_failures'])
        self.assertEqual(tx['coverage']['represented_normalized_nodes'],3)

    def test_two_same_baseline_candidates_merge_once_deterministically(self):
        self.make_two();self.make_stage(0,True);self.make_stage(1,True);a=self.acceptance();one=self.plan()
        a['stages']=list(reversed(a['stages']));self.f.write(self.acceptance_file,a);self.ah=m.sha((self.root/self.acceptance_file).read_bytes());two=self.plan()
        for tx in [one,two]:
            self.assertEqual(len(tx['new_environments']),2);self.assertEqual(tx['coverage']['represented_normalized_nodes'],5)
            self.assertEqual(tx['report_after']['computational_failures'],[]);self.assertEqual(len(tx['report_after']['series_attempts']),4)
        self.assertEqual(one['new_environments'],two['new_environments'])
        self.assertEqual(one['report_after']['series_attempts'],two['report_after']['series_attempts'])

    def test_partial_success_preserves_other_failure_verbatim(self):
        self.make_two();self.make_stage(0,True);self.acceptance();tx=self.plan()
        self.assertEqual(tx['report_after']['status'],'needs_retry')
        self.assertEqual(tx['report_after']['computational_failures'],[self.f.report['computational_failures'][1]])

    def test_zero_new_outputs_has_coverage_and_resolved_computation(self):
        self.make_stage(zero=True);self.acceptance();tx=self.plan()
        self.assertEqual(tx['new_environments'],[]);self.assertEqual(tx['report_after']['status'],'complete')
        self.assertEqual(tx['coverage']['represented_normalized_nodes'],2)

    def test_publication_is_additive_report_last_and_canonical_pending(self):
        self.make_stage();self.acceptance(canonical_old=True);tx=self.prepared();old=self.production();events=[]
        def observe(event):
            events.append(event)
            if event in ['prepared','installed-0','before_report_commit']:
                self.assertEqual((self.root/self.f.report_rel).read_bytes(),old[self.f.report_rel])
        result=self.publish(checkpoint=observe)
        self.assertEqual(result['status'],'published_canonical_audits_pending');self.assertFalse(result['canonical_admission']);self.assertFalse(result['goal_complete'])
        for name,data in old.items():
            if name!=self.f.report_rel:self.assertEqual((self.root/name).read_bytes(),data)
        for item in tx['new_environments']:
            self.assertEqual(m.sha((self.root/item['destination']).read_bytes()),item['sha256'])
            eid=item['summary']['environment_id'];self.assertFalse((self.root/(m.C+'audits/chemistry/full/'+eid+'.validation.json')).exists())
        self.assertEqual(events[-1],'after_report_commit')

    def test_retained_canonical_path_isolated_audit_copy_allowed(self):
        self.make_stage();a=self.acceptance();tx=self.prepared();self.assertEqual(len(tx['retained_audit_copies']),1)
        before=(self.root/a['audits'][self.f.old_eid]['file']).read_bytes();self.publish()
        self.assertEqual((self.root/tx['retained_audit_copies'][0]['destination']).read_bytes(),before)

    def test_committed_retry_is_checked_noop(self):
        self.make_stage();self.acceptance();self.prepared();one=self.publish();before=self.production();two=self.publish()
        self.assertTrue(two['idempotent_noop']);self.assertEqual(before,self.production());self.assertEqual(one['transaction_sha256'],two['transaction_sha256'])

    def test_final_receipt_directory_fsync_failure_blocks_idempotence(self):
        self.make_stage();self.acceptance();self.prepared()
        original=m.fsync_directory;run=self.root/(m.BASE+'runs/'+self.th)
        def fail_final_receipt(directory):
            if directory==run and (run/'committed.json').exists() and not (run/'needs_attention.json').exists():
                raise OSError('fixture receipt directory fsync failure')
            return original(directory)
        with mock.patch.object(m,'fsync_directory',side_effect=fail_final_receipt):
            with self.assertRaisesRegex(OSError,'receipt directory fsync'):self.publish()
        self.assertTrue((run/'committed.json').exists());self.assertTrue((run/'needs_attention.json').exists())
        before=self.production()
        with self.assertRaisesRegex(m.PublicationError,'needs attention'):self.publish()
        self.assertEqual(before,self.production())

    def test_preexisting_attention_plus_committed_is_not_a_successful_noop(self):
        self.make_stage();self.acceptance();self.prepared();self.publish()
        run=self.root/(m.BASE+'runs/'+self.th);m.write_absent(run/'needs_attention.json',m.encoded({'status':'needs_attention'}))
        before=self.production()
        with self.assertRaisesRegex(m.PublicationError,'manual'):self.publish()
        self.assertEqual(before,self.production())

    def test_interruption_before_report_commit_retains_before_image_and_refuses_retry(self):
        self.make_stage();self.acceptance();self.prepared();old=(self.root/self.f.report_rel).read_bytes()
        def stop(event):
            if event=='installed-0':raise RuntimeError('fixture interruption')
        with self.assertRaisesRegex(RuntimeError,'interruption'):self.publish(checkpoint=stop)
        self.assertEqual((self.root/self.f.report_rel).read_bytes(),old)
        run=self.root/(m.BASE+'runs/'+self.th);self.assertEqual((run/'report_before.json').read_bytes(),old)
        self.assertTrue((run/'needs_attention.json').exists())
        with self.assertRaisesRegex(m.PublicationError,'Interrupted journal'):self.publish()

    def test_interruption_after_report_commit_still_refuses_auto_completion(self):
        self.make_stage();self.acceptance();tx=self.prepared()
        def stop(event):
            if event=='after_report_commit':raise RuntimeError('fixture interruption')
        with self.assertRaises(RuntimeError):self.publish(checkpoint=stop)
        self.assertEqual(m.sha((self.root/self.f.report_rel).read_bytes()),tx['report_after_sha256'])
        with self.assertRaisesRegex(m.PublicationError,'Interrupted journal'):self.publish()

    def test_report_drift_before_commit_is_not_overwritten(self):
        self.make_stage();self.acceptance();self.prepared()
        def change(event):
            if event=='before_report_commit':self.f.write(self.f.report_rel,{'external':'change'})
        with self.assertRaisesRegex(m.PublicationError,'Report drift'):self.publish(checkpoint=change)
        self.assertEqual(json.loads((self.root/self.f.report_rel).read_bytes()),{'external':'change'})

    def test_report_drift_during_temporary_file_fsync_is_not_overwritten(self):
        self.make_stage();self.acceptance();self.prepared()
        directory=(self.root/self.f.report_rel).parent;original=m.fsync_directory;changed=[False]
        def change_during_fsync(path):
            if path==directory and not changed[0]:
                changed[0]=True;self.f.write(self.f.report_rel,{'external':'change during temporary fsync'})
            return original(path)
        with mock.patch.object(m,'fsync_directory',side_effect=change_during_fsync):
            with self.assertRaisesRegex(m.PublicationError,'Report drift during temporary'):self.publish()
        self.assertEqual(json.loads((self.root/self.f.report_rel).read_bytes()),{'external':'change during temporary fsync'})
        with self.assertRaisesRegex(m.PublicationError,'manual'):self.publish()

    def test_source_drift_rejected_before_any_journal(self):
        self.make_stage();self.acceptance();self.prepared();self.f.write(self.f.pool_rel,{})
        with self.assertRaises(ValueError):self.publish()
        self.assertFalse((self.root/(m.BASE+'runs')).exists())

    def test_live_multiprocessing_child_blocks_before_writes(self):
        self.make_stage();self.acceptance();self.prepared()
        with self.assertRaises(ValueError):self.publish(snapshot=lambda:{14:{'pid':14,'ppid':1,'started':'fixture','command':'python -c multiprocessing.spawn'}})
        self.assertFalse((self.root/(m.BASE+'runs')).exists())

    def test_unowned_scientific_process_blocks(self):
        self.make_stage();self.acceptance();self.prepared()
        with self.assertRaises(ValueError):self.publish(snapshot=lambda:{99:{'pid':99,'ppid':1,'started':'fixture','command':'python build_environments.py'}})

    def test_same_broad_lock_excludes_other_owner(self):
        self.make_stage();self.acceptance();self.prepared()
        with m.locks(self.root):
            with self.assertRaisesRegex(m.PublicationError,'owns lock'):self.publish()

    def test_missing_child_inventory_rejected(self):
        self.make_stage();self.acceptance();self.prepared();a=json.loads((self.root/self.apfile).read_bytes());a.pop('process_inventory')
        self.f.write(self.apfile,a);self.aph=m.sha((self.root/self.apfile).read_bytes())
        with self.assertRaisesRegex(m.PublicationError,'child'):self.publish()

    def test_wrong_concrete_approval_rejected(self):
        self.make_stage();self.acceptance();self.prepared();a=json.loads((self.root/self.apfile).read_bytes());a['transaction_sha256']='0'*64
        self.f.write(self.apfile,a);self.aph=m.sha((self.root/self.apfile).read_bytes())
        with self.assertRaisesRegex(m.PublicationError,'approval'):self.publish()

    def test_forged_transaction_cannot_clear_other_failure(self):
        self.make_two();self.make_stage(0,True);self.acceptance();tx=self.plan();tx['report_after']['computational_failures']=[]
        tx['report_after']['status']='complete';tx['report_after_sha256']=m.sha(m.encoded(tx['report_after']));self.prepared(tx)
        with self.assertRaisesRegex(m.PublicationError,'reconciliation'):self.publish()

    def test_audit_failed_and_partial_coverage_rejected(self):
        self.make_stage();a=self.acceptance();eid=next(iter(self.new_envs));row=a['audits'][eid]
        for mutate in [lambda j:j.update(passed=False),lambda j:j['runtime']['counts'].update(successful_steps=0)]:
            original=(self.root/row['file']).read_bytes();j=json.loads(original);mutate(j);self.f.write(row['file'],j)
            row['sha256']=m.sha((self.root/row['file']).read_bytes());self.f.write(self.acceptance_file,a);self.ah=m.sha((self.root/self.acceptance_file).read_bytes())
            with self.assertRaises(m.PublicationError):self.plan()
            (self.root/row['file']).write_bytes(original)

    def test_audit_original_path_must_match_input(self):
        self.make_stage();a=self.acceptance();eid=next(iter(self.new_envs));a['audits'][eid]['environment_file']=m.C+'environments/'+eid+'.json'
        self.f.write(self.acceptance_file,a);self.ah=m.sha((self.root/self.acceptance_file).read_bytes())
        with self.assertRaisesRegex(m.PublicationError,'ownership/path'):self.plan()

    def test_missing_audit_and_wrong_resolved_signature_rejected(self):
        self.make_stage();a=self.acceptance();a['resolved_failure_sha256']=[];self.f.write(self.acceptance_file,a);self.ah=m.sha((self.root/self.acceptance_file).read_bytes())
        with self.assertRaisesRegex(m.PublicationError,'signature'):self.plan()
        a=self.acceptance();a['audits'].pop(next(iter(self.new_envs)));self.f.write(self.acceptance_file,a);self.ah=m.sha((self.root/self.acceptance_file).read_bytes())
        with self.assertRaisesRegex(m.PublicationError,'audit set'):self.plan()

    def test_duplicate_candidate_rejected(self):
        self.make_stage();a=self.acceptance();a['stages']*=2;self.f.write(self.acceptance_file,a);self.ah=m.sha((self.root/self.acceptance_file).read_bytes())
        with self.assertRaisesRegex(m.PublicationError,'Duplicate/unknown'):self.plan()

    def test_source_and_retained_node_corruption_blocked(self):
        self.make_stage();self.acceptance();self.f.write(m.C+self.f.old_summary['file'],{'wrong':'source'})
        with self.assertRaises(ValueError):self.plan()

    def test_new_canonical_audit_collision_rejected_even_matching_hash(self):
        self.make_stage();a=self.acceptance();eid=next(iter(self.new_envs))
        self.f.write(m.C+'audits/chemistry/full/'+eid+'.validation.json',(self.root/a['audits'][eid]['file']).read_bytes())
        with self.assertRaisesRegex(m.PublicationError,'canonical audit collision'):self.plan()

    def test_retained_matching_failed_baseline_never_overwritten(self):
        self.make_stage();a=self.acceptance(canonical_old=True);p=self.root/a['audits'][self.f.old_eid]['file'];j=json.loads(p.read_bytes());j['passed']=False;p.write_bytes(m.encoded(j))
        a['audits'][self.f.old_eid]['sha256']=m.sha(p.read_bytes());self.f.write(self.acceptance_file,a);self.ah=m.sha((self.root/self.acceptance_file).read_bytes());before=p.read_bytes()
        with self.assertRaisesRegex(m.PublicationError,'audit failed'):self.plan()
        self.assertEqual(p.read_bytes(),before)

    def test_destination_race_cannot_overwrite_external_file(self):
        self.make_stage();self.acceptance();tx=self.prepared();dest=tx['new_environments'][0]['destination']
        def collision(event):
            if event=='prepared':self.f.write(dest,b'external')
        with self.assertRaisesRegex(m.PublicationError,'Destination appeared'):self.publish(checkpoint=collision)
        self.assertEqual((self.root/dest).read_bytes(),b'external')

    def test_later_old_sibling_proposal_fails_after_partial_publication(self):
        self.make_two();self.make_stage(0,True);self.make_stage(1,True);all_stages=self.stages[:]
        self.stages=[all_stages[0]];self.new_envs={eid:name for eid,name in self.new_envs.items() if '/stage-0/' in name}
        self.acceptance();self.prepared();self.publish()
        self.stages=[all_stages[1]];self.new_envs={};self.acceptance()
        with self.assertRaises(ValueError):self.plan()

    def test_unknown_manifest_refused(self):
        self.make_stage();self.acceptance();self.allowed.clear()
        with self.assertRaisesRegex(m.PublicationError,'Unreviewed candidate'):self.plan()

    def test_bad_stage_completion_and_failed_history_not_accepted(self):
        row=self.make_stage();self.acceptance();path=self.root/row['directory']/'completion.json';j=json.loads(path.read_bytes());j['status']='worker_failed';path.write_bytes(m.encoded(j))
        row['completion_sha256']=m.sha(path.read_bytes());self.acceptance()
        with self.assertRaisesRegex(m.PublicationError,'Unsuccessful'):self.plan()

    def test_path_escape_and_json_ambiguity_rejected(self):
        for name in ['../x','/x','a/../x']:
            with self.assertRaises(m.PublicationError):m.safe(self.root,name)
        with self.assertRaises(m.PublicationError):m.parse('{"x":1,"x":2}')
        with self.assertRaises(m.PublicationError):m.parse('{"x":NaN}')

    def test_different_stage_baseline_never_merged(self):
        self.make_two();self.make_stage(0,True)
        self.f.report['extra_baseline_change']='fixture';self.f.persist()
        self.make_stage(1,True);self.acceptance()
        with self.assertRaisesRegex(ValueError,'Pin drift'):self.plan()

    def test_staged_wrong_source_record_is_not_accepted(self):
        self.make_stage();self.acceptance();name=next(iter(self.new_envs.values()));env=json.loads((self.root/name).read_bytes())
        env['nodes'][0]['measurement']['source_records'][0]['value']=999;self.f.write(name,env)
        with self.assertRaises(ValueError):self.plan()

    def test_wrong_target_in_staged_file_is_not_accepted(self):
        self.make_stage();self.acceptance();name=next(iter(self.new_envs.values()));env=json.loads((self.root/name).read_bytes())
        env['metadata']['source_metadata']['target']='different assay';self.f.write(name,env)
        with self.assertRaises(ValueError):self.plan()

    def test_invalid_baseline_source_disposition_is_rejected(self):
        self.f.report['unrepresented_normalized_nodes'][1]['source_ids']=[];self.f.persist()
        self.make_stage();self.acceptance()
        with self.assertRaisesRegex(m.PublicationError,'source disposition'):self.plan()

    def test_unknown_source_row_cannot_be_lost_from_coverage(self):
        self.f.rows.append({'id':'missing','value':1});self.f.report['source_rows']=5;self.f.persist()
        self.make_stage();self.acceptance()
        with self.assertRaisesRegex(m.PublicationError,'Unaccounted/unknown'):self.plan()

    def test_before_images_are_independent_copies_and_pinned(self):
        self.make_stage();self.acceptance(canonical_old=True);tx=self.prepared();self.publish()
        run=self.root/(m.BASE+'runs/'+self.th)
        for name in tx['inventory_before']['environments']+tx['inventory_before']['audits']:
            before=run/'before-images'/name;live=self.root/name
            self.assertEqual(before.read_bytes(),live.read_bytes());self.assertNotEqual(before.stat().st_ino,live.stat().st_ino)
        changed=run/'before-images'/tx['inventory_before']['environments'][0];changed.write_bytes(b'bad')
        with self.assertRaisesRegex(m.PublicationError,'before-image drift'):self.publish()

    def test_committed_receipt_cannot_hide_added_output(self):
        self.make_stage();self.acceptance();self.prepared();self.publish()
        run=self.root/(m.BASE+'runs/'+self.th);p=run/'committed.json';receipt=json.loads(p.read_bytes())
        extra=m.C+'environments/'+self.f.pid+'__unapproved.json';self.f.write(extra,{})
        receipt['inventory_after']['environments'].append(extra);receipt['inventory_after']['environments'].sort();p.write_bytes(m.encoded(receipt))
        with self.assertRaisesRegex(m.PublicationError,'receipt mismatch'):self.publish()

    def test_code_drift_after_prepare_stops_publication(self):
        self.make_stage();self.acceptance();self.prepared();self.f.write(m.SELF,b'changed')
        with self.assertRaisesRegex(m.PublicationError,'approval'):self.publish()

    def test_missing_coordinator_lock_is_not_created(self):
        self.make_stage();self.acceptance();self.prepared();p=self.root/(m.C+'reports/alignment_recovery_queue.lock');p.unlink()
        with self.assertRaisesRegex(m.PublicationError,'lock missing'):self.publish()
        self.assertFalse(p.exists())


if __name__=='__main__':unittest.main()
