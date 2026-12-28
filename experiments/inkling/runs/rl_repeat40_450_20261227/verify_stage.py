"""Load the matching pilot before the historical training stack adds other import paths."""
import pilot
from pathlib import Path
import sys
import verify

def main(stage):
    root=Path(__file__).resolve().parent
    assert Path(pilot.__file__).resolve()==root/'pilot.py' and verify.pilot is pilot
    assert Path(verify.__file__).resolve()==root/'verify.py'
    lock=pilot.locked()
    out=root/f'stage{stage}'
    assert (out/'report.json').is_file() and not list(out.rglob('reject.json'))
    b,cases,plan=pilot.prepare(stage,out)
    verify.verify_records(out,b,cases,plan)
    pilot.check_report(out)

if __name__=='__main__':
    assert sys.argv[1:] in (['1'],['2'])
    main(int(sys.argv[1]))
