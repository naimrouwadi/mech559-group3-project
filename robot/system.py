"""Recalculate all subsystem interfaces until their feedback is consistent."""
from copy import deepcopy
import math
from subsystems.chassis.naim import calculate as chassis
from subsystems.powertrain.abdul import calculate as powertrain
from subsystems.lifter.makram import calculate as lifter
from robot.config import validate_outputs

def same_interfaces(old,new,rtol,atol):
    return all(set(old[k])==set(new[k]) and all(
        math.isclose(old[k][x],new[k][x],rel_tol=rtol,abs_tol=atol)
        for x in new[k]) for k in new)

def run_system(config, powertrain_model=None, lifter_model=None):
    models={'powertrain':powertrain if powertrain_model is None else powertrain_model,
            'lifter':lifter if lifter_model is None else lifter_model}
    state=deepcopy(config['provisional_interfaces'])
    current=chassis(config['shared'],config['chassis'],state)
    state['chassis']=current['outputs']
    opts=config['coupling']
    history=[]
    for iteration in range(1,opts['max_iterations']+1):
        previous=deepcopy(state)
        status={}
        for owner in ['powertrain','lifter']:
            context={'shared':deepcopy(config['shared']),**deepcopy(state)}
            result=models[owner](deepcopy(config[owner]),context)
            status[owner]='placeholder' if result is None else 'implemented'
            values=config['provisional_interfaces'][owner] if result is None else result
            state[owner]=validate_outputs(owner,values)
        current=chassis(config['shared'],config['chassis'],state)
        state['chassis']=current['outputs']
        history.append({'iteration':iteration,'vehicle_mass_kg':current['metrics']['vehicle_mass_kg'],
                        'frame_mass_kg':current['metrics']['frame_mass_kg']})
        if same_interfaces(previous,state,opts['relative_tolerance'],opts['absolute_tolerance']):
            return {'chassis':current,'interfaces':state,'status':{'chassis':'implemented',**status},
                    'all_subsystems_implemented':all(s=='implemented' for s in status.values()),
                    'coupling_converged':True,'iterations':iteration,'history':history}
    raise RuntimeError(f"Subsystem feedback did not converge within {opts['max_iterations']} iterations; no successful result was produced.")
