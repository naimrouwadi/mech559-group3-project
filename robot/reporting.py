"""Write a complete, fresh set of generated results for the current inputs."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import pandas as pd


def write_results(folder, config, system, checks, trends, trend_note):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    summary={
        'project':'MECH559 Group3 Project',
        'generated_utc':datetime.now(timezone.utc).isoformat(),
        'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
        'status':'all_subsystems_implemented' if system['all_subsystems_implemented'] else 'partial_project_using_provisional_interfaces',
        'subsystems':system['status'],'coupling_converged':system['coupling_converged'],
        'coupling_iterations':system['iterations'],'interfaces':system['interfaces'],
        'chassis':system['chassis']['metrics'],
        'monotonicity_available':trends is not None,'monotonicity_note':trend_note,
        'scope':'Separate simply supported members; vertical loads; four corner supports.'}
    for name,table in {**system['chassis']['tables'],**checks}.items():
        table.to_csv(folder/(name+'.csv'),index=False)
    # Always overwrite this file, including when no reliable sign table is available.
    if trends is None:
        trends=pd.DataFrame(columns=['w','h','t','L','B'])
        trends.index.name='Response'
    trends.to_csv(folder/'local_monotonicity.csv')
    pd.DataFrame(system['history']).to_csv(folder/'coupling_history.csv',index=False)
    (folder/'inputs_used.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
    lines=['# Current calculation results','',f"Project status: **{summary['status']}**.",'',
           'Abdul and Makram have blank calculation slots. Until implemented, the coordinator uses the explicitly named provisional interfaces in config/inputs.json.',
           '', '| Subsystem | Status |','|---|---|']
    lines += [f'| {k} | {v} |' for k,v in system['status'].items()]
    lines += ['', '| Chassis quantity | Value |','|---|---|']
    lines += [f'| {k} | {v:.8g} |' for k,v in system['chassis']['metrics'].items()]
    lines += ['', '## Checks', '',
              'Standard beam formulas, actual crossbar calculation, equilibrium, symmetry, zero/support loads and shared-mass response checks passed.',
              '', '## Local monotonicity', '',trend_note,'',
              '+ = increasing; - = decreasing; blank = unchanged. Signs apply to signed g residuals, with feasibility g <= 0.', '',
              'The table is local to this design and holds partner outputs fixed; it is not a proof over the whole design range.']
    if len(trends):
        lines += ['', '| Response | w | h | t | L | B |','|---|---|---|---|---|---|']
        lines += ['| '+str(index)+' | '+' | '.join(row)+' |' for index,row in trends.iterrows()]
    (folder/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Commit marker written last. On failure, run.py replaces it with an error record.
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary
