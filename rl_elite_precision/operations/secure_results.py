"""Verify finished artifacts, archive exact file sets, and verify S3 readback."""
import datetime
import hashlib
import json
import math
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT=Path('/opt/medchem-elite-precision')
PREFIX='s3://claude-gpu-jobs-262325793786-us-east-1/jobs/medchem-elite3x-8b-20261126-v3'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read(path):return json.loads(path.read_text())

def main():
    subprocess.run(['aws','s3','cp',PREFIX+'/operations/current-lifecycle.json',str(ROOT/'current-lifecycle.json'),'--only-show-errors'],check=True)
    lifecycle=read(ROOT/'current-lifecycle.json');r=ROOT/'results'
    for name,expected in lifecycle['files'].items():assert digest(ROOT/name)==expected,name
    assert digest(ROOT/lifecycle['active_remote_bundle'])==lifecycle['bundle_sha256']
    report=read(r/'report.json');complete=read(r/'complete.json');checkpoint=read(r/'checkpoint/metadata.json')
    assert report['status']=='complete' and report['audited_episodes']==400
    assert report['groups']==25 and report['optimizer_updates']==5 and report['zero_advantage_groups']==20
    assert (r/'precision-driver-exit-code.txt').read_text().strip()=='0'
    assert complete['groups']==checkpoint['completed_groups']==25
    assert complete['final_adapter_sha256']==checkpoint['adapter_sha256']
    assert digest(r/'final-adapter/adapter_model.safetensors')==digest(r/'checkpoint/adapter/adapter_model.safetensors')
    metrics=[read(p) for p in sorted((r/'train').glob('group-*/metrics.json'))]
    assert len(metrics)==25
    for index,m in enumerate(metrics):
        assert m['group']==index and len(m['rewards'])==8
        assert m['optimizer_step']==(len(set(m['rewards']))>1)
        if index:assert metrics[index-1]['adapter_after']==m['adapter_before']
        if m['optimizer_step']:
            assert math.isfinite(m['gradient_norm']) and m['gradient_norm']>0 and m['parameter_delta_l2']>0
            assert m['adapter_before']!=m['adapter_after']
            assert all(x['mean']<=.05 and x['max']<=1 for x in m['likelihood_discrepancy'])
        else:assert m['parameter_delta_l2']==0 and m['adapter_before']==m['adapter_after']
    assert metrics[-1]['adapter_after']==complete['final_adapter_sha256']
    for phase,count,version in [('baseline',100,0),('final',100,25)]:
        rows=[read(p) for p in (r/phase).glob('*/sample-*/result.json')]
        assert len(rows)==count and all(x['behavior_version']==version for x in rows)
    assert len(list((r/'train').glob('group-*/sample-*/result.json')))==200
    verification=dict(status='passed',verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        replay_audited_episodes=400,source_files_verified=len(lifecycle['files']),
        adapter_file_sha256=digest(r/'final-adapter/adapter_model.safetensors'),
        adapter_state_sha256=complete['final_adapter_sha256'],checkpoint_matches_final_adapter=True,
        optimizer_updates=5,zero_advantage_groups=20,precision_retries=sum(x.get('precision_retries',0) for x in metrics),
        trained_turns=sum(len(x['likelihood_discrepancy']) for x in metrics),
        starting_pass_rate=report['starting_pass_rate'],final_pass_rate=report['final_pass_rate'],delta=report['delta'])
    (r/'final-verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    (r/'compute-lifecycle-before-cleanup.json').write_text(json.dumps(lifecycle,indent=2)+'\n')
    lineage=read(ROOT/'rl_elite_precision/lineage.json')
    parent=Path('/opt/medchem-elite-batched')
    assert digest(parent/'bundle.tar.gz')==lineage['parent_bundle_sha256']
    assert digest(parent/'results/experiment.json')==lineage['parent_experiment_sha256']
    pc=read(parent/'results/checkpoint/metadata.json')
    assert pc['completed_groups']==11 and pc['adapter_sha256']==lineage['parent_adapter_sha256']
    receipts=[]
    for root,source,label,prefix,extras in [
        (ROOT,'rl_elite_precision','final-v3',PREFIX,[lifecycle['active_remote_bundle']]),
        (parent,'rl_elite_batched','preserved-v2',lineage['parent_s3_prefix'],['bundle.tar.gz','likelihood_diagnostic.py','precision_probe.py','setup.log'])]:
        entries=['results',source]+[x for x in extras if (root/x).exists()]
        files={}
        for entry in entries:
            base=root/entry
            paths=base.rglob('*') if base.is_dir() else [base]
            for path in sorted(paths):
                assert not path.is_symlink(),str(path)
                if path.is_file():files[str(path.relative_to(root))]=dict(bytes=path.stat().st_size,sha256=digest(path))
        manifest=root/'SNAPSHOT_MANIFEST.json'
        manifest.write_text(json.dumps(dict(label=label,files=files),indent=2)+'\n')
        archive=Path('/opt/dlami/nvme')/('medchem-'+label+'-snapshot.tar.gz')
        with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
            for entry in entries+['SNAPSHOT_MANIFEST.json']:tar.add(root/entry,arcname=entry)
        checksum=digest(archive);uri=prefix+'/artifacts/'+archive.name
        subprocess.run(['aws','s3','cp',str(archive),uri,'--metadata','sha256='+checksum,'--only-show-errors'],check=True)
        copied=hashlib.sha256()
        with tempfile.TemporaryFile() as errors:
            proc=subprocess.Popen(['aws','s3','cp',uri,'-','--only-show-errors'],stdout=subprocess.PIPE,stderr=errors)
            for chunk in iter(lambda:proc.stdout.read(1024*1024),b''):copied.update(chunk)
            code=proc.wait()
            if code:
                errors.seek(0);raise RuntimeError(errors.read().decode())
        assert copied.hexdigest()==checksum
        receipt=dict(label=label,s3_uri=uri,sha256=checksum,bytes=archive.stat().st_size,
                     files=len(files),s3_full_readback_verified=True)
        receipts.append(receipt);print(json.dumps(receipt),flush=True)
    output=dict(verification=verification,snapshots=receipts)
    receipt_path=ROOT/'snapshot-receipts.json';receipt_path.write_text(json.dumps(output,indent=2)+'\n')
    subprocess.run(['aws','s3','cp',str(receipt_path),PREFIX+'/artifacts/snapshot-receipts.json','--only-show-errors'],check=True)
    subprocess.run(['aws','s3','cp',str(r/'final-verification.json'),PREFIX+'/results/final-verification.json','--only-show-errors'],check=True)
    print(json.dumps({**verification, 'status':'secured'}),flush=True)

if __name__=='__main__':main()
