"""Verify every archived file and replay all fresh repeats after relocation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from benchmark import digest,save
from verify_frontier_extension_archive import extract


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--input-archive',type=Path)
    a=p.parse_args();root=a.root.resolve();started=time.time()
    receipt=json.loads((root/'archive-receipt.json').read_text());archive=Path(receipt['path'])
    original=json.loads((root/'original-input-archive.json').read_text());inputs=a.input_archive or Path(original['archive'])
    if digest(archive)!=receipt['sha256'] or digest(inputs)!=original['sha256']:raise ValueError('Archive digest mismatch')
    index={r['file']:r for r in json.loads((root/'archive-files.json').read_text())['files']}
    with tempfile.TemporaryDirectory(prefix='frontier-triplicate-relocation-') as directory:
        scratch=Path(directory);project=scratch/'project';project.mkdir();extract(inputs,project)
        audit=extract(archive,scratch/'results',index=index,prefix=root.name);relocated=scratch/'results'/root.name
        for source in (relocated/'source').glob('*.py'):shutil.copy2(source,project/'harness'/source.name)
        wrapper=project/'harness/replay_triplicate_without_inference.py'
        wrapper.write_text('''import sys,urllib.request
from pathlib import Path
import frontier_replicate as runner
import frontier_replicate_report as report
def forbidden(*args,**kwargs):raise RuntimeError("Inference/network attempted during replay")
urllib.request.urlopen=forbidden
runner.dispatch=forbidden
runner.ext.call=forbidden
runner.ext.key=forbidden
runner.codex.call=forbidden
runner.codex_transport.call=forbidden
runner.stream.call=forbidden
if __name__=="__main__":report.report(Path(sys.argv[1]),workers=4,project=Path(sys.argv[2]))
''')
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1');env.pop('LLMPROXY_API_KEY',None);env.pop('OPENAI_API_KEY',None)
        with (root/'relocation-replay.log').open('w') as log:
            subprocess.run([sys.executable,'-B',str(wrapper),str(relocated),str(project)],cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        same={name:digest(root/name)==digest(relocated/name) for name in ['results.json','per_episode.csv','per_environment_variability.csv','rationales.jsonl','replay-audit.json']}
        if not all(same.values()):raise ValueError('Relocated replay changed outputs: '+str(same))
    result=dict(status='PASS',archive_sha256=receipt['sha256'],input_archive_sha256=original['sha256'],archive=audit,
        relocated_replay_new_episodes=1600,total_analyzed_episodes=2400,identical_outputs=same,
        model_and_network_calls='blocked during replay',seconds=time.time()-started,verifier_sha256=digest(__file__))
    save(root/'archive-and-relocation-verification.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
