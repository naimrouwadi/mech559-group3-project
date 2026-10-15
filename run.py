"""One command to recalculate the project, or watch local input/code changes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from robot.config import DEFAULT_CONFIG,ROOT,load_config
from robot.system import run_system
from robot.verification import simple_checks,local_monotonicity
from robot.reporting import write_results


def fingerprint(config):
    paths=[Path(config),ROOT/'run.py',*sorted((ROOT/'robot').rglob('*.py')),
           *sorted((ROOT/'subsystems').rglob('*.py'))]
    return tuple((str(p),hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None) for p in paths)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--watch',action='store_true',help='Rerun when local input or calculation files change; Ctrl+C stops.')
    parser.add_argument('--skip-trends',action='store_true',help='Omit the slower local derivative checks for this run.')
    args=parser.parse_args()
    if args.watch:
        command=[sys.executable,str(ROOT/'run.py'),'--config',str(args.config.resolve()),'--output',str(args.output.resolve())]
        if args.skip_trends:
            command.append('--skip-trends')
        print('Watching local inputs and calculation files. Ctrl+C stops.',flush=True)
        previous=None
        try:
            while True:
                current=fingerprint(args.config)
                if current!=previous:
                    subprocess.run(command,cwd=ROOT,check=False)
                    previous=current
                time.sleep(1)
        except KeyboardInterrupt:
            return 0
    try:
        config=load_config(args.config)
        system=run_system(config)
        checks=simple_checks(config,system)
        trends,note=(None,'Skipped for this run.') if args.skip_trends else local_monotonicity(config,system['interfaces'])
        summary=write_results(args.output,config,system,checks,trends,note)
    except Exception as exc:
        args.output.mkdir(parents=True,exist_ok=True)
        failure={'status':'failed','error':str(exc),'previous_tables_are_not_current':True}
        (args.output/'summary.json').write_text(json.dumps(failure,indent=2)+'\n',encoding='utf-8')
        (args.output/'report.md').write_text('# Calculation failed\n\n'+str(exc)+'\n\nPrevious CSV tables are not current.\n',encoding='utf-8')
        print(f'Calculation failed: {exc}',file=sys.stderr)
        return 1
    print('MECH559 Group3 Project')
    print('Status: '+summary['status'])
    for name,value in summary['chassis'].items():
        print(f'  {name}: {value:.8g}')
    print('Results: '+str(args.output.resolve()))
    print('Partner slots use provisional inputs until Abdul and Makram implement them.')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
