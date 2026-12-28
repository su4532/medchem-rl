"""Finish this bounded local job, preserving frozen source and resume state."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
PYTHON=ROOT.parent/'.venv-tinker/bin/python'


def read(path):return json.loads(path.read_text())


def save(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def alive(pid):
    result=subprocess.run(['ps','-p',str(pid),'-o','stat=,command='],text=True,capture_output=True)
    line=result.stdout.strip()
    if not line or line.split()[0].startswith('Z'):
        return False
    return str(ROOT/'source/run.py') in line


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=read(ROOT/'results/report.json')
    records=[read(f) for f in sorted((ROOT/'results/training').glob('group-*/metrics.json'))]
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    if records:
        axes[0].plot([r['updates']-int(r['optimizer_step']) for r in records],
                     [r['summary']['elite_recall_percent'] for r in records],marker='o',
                     label='Training samples before update (8 rollouts)')
    base=read(ROOT/'results/evaluations/base-selection/summary.json')['elite_recall_percent']
    axes[0].axhline(base,color='gray',linestyle='--',label='Untrained selection baseline')
    evaluations=sorted((ROOT/'results/evaluations').glob('update-*/summary.json'))
    if evaluations:
        axes[0].plot([int(f.parent.name.split('-')[1]) for f in evaluations],[read(f)['elite_recall_percent'] for f in evaluations],marker='s',label='Fixed-seed evaluation')
    axes[0].set(xlabel='Optimizer updates',ylabel='Elite recall (%)',ylim=(0,105),title='Same-environment learning curve')
    axes[0].legend(fontsize=8)
    b=[read(f) for f in sorted((ROOT/'results/evaluations/base-confirmation').glob('sample-*/result.json'))]
    t=[read(f) for f in sorted((ROOT/'results/evaluations/trained-confirmation').glob('sample-*/result.json'))]
    for a,z in zip(b,t,strict=True):axes[1].plot([0,1],[a['elite_recall_percent'],z['elite_recall_percent']],color='gray',alpha=.3)
    axes[1].plot([0,1],[report['baseline']['elite_recall_percent'],report['trained']['elite_recall_percent']],color='#19766b',marker='o',linewidth=3,label='Mean of 16 paired seeds')
    axes[1].set(xticks=[0,1],xticklabels=['Untrained','Selected trained'],ylabel='Elite recall (%)',ylim=(0,105),title='Fresh rollout seeds, same environment')
    axes[1].legend(fontsize=8)
    fig.suptitle('P2X3: 196 compounds, 24 elites, 58 measurements including start',fontsize=11)
    fig.savefig(ROOT/'results/learning-curve.png',dpi=180)
    plt.close(fig)


def main():
    import fcntl
    lock=(ROOT/'results/watcher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status_path=ROOT/'results/supervisor.json'
    state=read(status_path) if status_path.exists() else dict(restarts=0,pid=read(ROOT/'launch.json')['pid'])
    transient=('timed out','timeout','connection','429','502','503','504','serviceunavailable','ratelimit','remoteprotocolerror')
    while not (ROOT/'results/report.json').exists():
        if not alive(state['pid']):
            failure=read(ROOT/'results/interruption.json') if (ROOT/'results/interruption.json').exists() else dict(reason='Worker exited without report')
            text=json.dumps(failure).lower()
            if state['restarts']>=3 or not any(term in text for term in transient):
                state.update(status='needs_attention',failure=failure,updated_at=time.time());save(status_path,state);return
            time.sleep(20)
            log=(ROOT/'launcher.log').open('ab',buffering=0)
            worker=subprocess.Popen([str(PYTHON),'-u',str(ROOT/'source/run.py')],cwd=ROOT.parent,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(restarts=state['restarts']+1,pid=worker.pid)
        state.update(status='running',updated_at=time.time())
        save(status_path,state)
        time.sleep(20)
    state.update(status='verifying',updated_at=time.time());save(status_path,state)
    result=subprocess.run([str(PYTHON),str(ROOT/'audit_results.py')],cwd=ROOT.parent,text=True,capture_output=True)
    (ROOT/'results/replay-log.txt').write_text(result.stdout+result.stderr)
    if result.returncode:
        state.update(status='needs_attention',failure='Independent result replay failed',updated_at=time.time());save(status_path,state);return
    # Plotting uses the established plotting environment, without changing the
    # frozen SDK environment used by the worker.
    result=subprocess.run([str(ROOT.parent/'pilot/.venv/bin/python'),str(__file__),'--plot'],cwd=ROOT.parent,text=True,capture_output=True)
    (ROOT/'results/plot-log.txt').write_text(result.stdout+result.stderr)
    report=read(ROOT/'results/report.json')
    text=(f"P2X3 single-environment potency-bonus overfit check\n"
          f"196 compounds; 24 elites; 58 measurements including start (30%).\n"
          f"All elites can be recovered legally in 25 total measurements.\n"
          f"Protein context: assay-cited 397-aa P126 sequence, explicitly selected by user over UniProt R126.\n"
          f"Fresh paired evaluation: {report['baseline']['episodes']} seeds per policy.\n"
          f"Untrained mean elite recall: {report['baseline']['elite_recall_percent']:.2f}%\n"
          f"Trained mean elite recall: {report['trained']['elite_recall_percent']:.2f}%\n"
          f"Change: {report['comparison']['mean_delta_pp']:+.2f} percentage points\n"
          f"Updates: {report['progress']['updates']}\n"
          f"Selected trained checkpoint update: {report['selected_trained_checkpoint']['update']}\n"
          f"Stopping reason: {report['stop_reason']}\n"
          f"Predeclared sanity criterion passed: {report['passes_predeclared_sanity_check']}\n"
          f"Independent graph/assay/reward replay: PASS\n"
          f"This tests instance overfitting, not held-out environment generalization.\n")
    (ROOT/'results/REPORT.txt').write_text(text)
    state.update(status='complete' if report['status']=='complete' else 'needs_attention',
                 report_status=report['status'],plot_created=result.returncode==0,updated_at=time.time());save(status_path,state)


if __name__=='__main__':
    if '--plot' in sys.argv:plot()
    else:main()
