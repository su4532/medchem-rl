"""Verify the resumed run's actual new requests without another model call."""
import hashlib
import time
from pathlib import Path

import tinker
from tml_renderers import renderers

from benchmark import ROOT,read,save


def main():
    receipt=read(ROOT/'evidence/production-resumed.json');run=Path(read(ROOT/'plan.json')['source_run'])
    c=read(run/'configuration.json');progress=read(run/'results/progress.json')
    changed=[name for name,wanted in read(run/'frozen-hashes.json').items()
             if hashlib.sha256((run/name).read_bytes()).hexdigest()!=wanted]
    sequence=read(run/'private/sequence-provenance.json')['chains'][0]['amino_acid_sequence']
    assert len(sequence)==397 and sequence[125]=='P' and not changed
    assert progress['updates']==3 and c['target_updates']==50
    info_path=run/'results/provider-info.json';assert info_path.stat().st_mtime>receipt['resumed_at']
    info=read(info_path)['model_info'];assert info['model_data']['model_name']==c['model'] and info['lora_rank']==8
    requests=sorted(p for p in (run/'results/training/group-003').glob('sample-*/request-*.json') if p.stat().st_mtime>receipt['resumed_at'])
    assert requests,'No new post-resumption request observed'
    renderer=renderers.Inkling2(effort=c['effort']);prefixes=set()
    for path in requests:
        row=read(path);assert row['behavior_version']==receipt['checkpoint']
        prefix=row['messages'][0]['content'];prefixes.add(prefix)
        assert row['messages'][0]['role']=='system' and sequence in prefix
        decoded=renderer.tokenizer.decode(tinker.ModelInput.model_validate(row['prompt']).to_ints())
        assert prefix in decoded
    assert len(prefixes)==1
    result=dict(pass_all=True,verified_at=time.time(),frozen_files_unchanged=True,committed_updates=progress['updates'],target_updates=c['target_updates'],
                resumed_checkpoint=receipt['checkpoint'],training_model_id=info['model_id'],
                restore_api='create_training_client_from_state_with_optimizer',new_requests_checked=len(requests),
                sequence_length=len(sequence),residue_126=sequence[125],sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
                exact_sequence_in_stable_system_prefix_and_rendered_tokens=True,
                requested_assay_budget_percent=c['assay_budget_percent'],auxiliary_progress_weight=c['auxiliary_progress_weight'],
                phase=read(run/'results/operation.json')['phase'])
    save(ROOT/'evidence/production-live-resume-audit.json',result);print(result)


if __name__=='__main__':main()
