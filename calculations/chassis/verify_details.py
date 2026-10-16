"""Independent member/caster verification and numerical sensitivity evidence.

Run beside chassis.py: python verify_details.py
Outputs CSV evidence and JSON in the repository's results/chassis_verification folder.
Uses closed-form point-load superposition (not the model's polynomial solver).
"""
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
import pandas as pd
import chassis


def independent_beam(span, loads, q, E, I):
    """Positive downward deflection from classical point-load Green functions."""
    RA=q*span/2+sum(P*(span-a)/span for a,P in loads)
    RB=q*span/2+sum(P*a/span for a,P in loads)
    def displacement(x):
        value=q*x*(span**3-2*span*x*x+x**3)/(24*E*I)
        for a,P in loads:
            b=span-a
            if x<=a:
                value+=P*b*x*(span**2-b*b-x*x)/(6*span*E*I)
            else:
                u=span-x
                value+=P*a*u*(span**2-a*a-u*u)/(6*span*E*I)
        return value
    # Golden-section maximization is independent of the model's derivative roots.
    lo,hi=0.,span
    ratio=(5**0.5-1)/2
    c,d=hi-ratio*(hi-lo),lo+ratio*(hi-lo)
    for _ in range(100):
        if displacement(c)>displacement(d):
            hi,d=d,c; c=hi-ratio*(hi-lo)
        else:
            lo,c=c,d; d=lo+ratio*(hi-lo)
    x_delta=(lo+hi)/2
    breaks=sorted(set([0.,span]+[a for a,P in loads]))
    candidates=breaks.copy()
    shears=[]
    for left,right in zip(breaks[:-1],breaks[1:]):
        loaded=sum(P for a,P in loads if a<=left)
        shears += [RA-q*left-loaded,RA-q*right-loaded]
        root=(RA-loaded)/q if q else -1
        if left<root<right: candidates.append(root)
    moments=[RA*x-q*x*x/2-sum(P*max(x-a,0.) for a,P in loads) for x in candidates]
    idx=int(np.argmax(np.abs(moments)))
    return np.array([abs(moments[idx]),max(abs(v) for v in shears),
                     displacement(x_delta),RA,RB]),candidates[idx],x_delta


def build_evidence(config=None):
    config=deepcopy(chassis.BASELINE_INPUTS if config is None else config)
    sh,d,interfaces=config['shared'],config['chassis'],config['assumed_partner_values']
    result=chassis.calculate(sh,d,interfaces)
    sec=result['section']; A,I,Q,q=sec['A'],sec['I'],sec['Q'],sec['q']
    L,B=d['wheelbase_m'],d['track_width_m']; E=d['young_modulus_Pa']
    g,mp=sh['gravity_m_s2'],sh['payload_mass_kg']
    ma=d['bracket_mass_kg']; mb=interfaces['powertrain']['battery_mass_kg']
    mo=interfaces['powertrain']['equipment_mass_kg']; ml=interfaces['lifter']['structural_mass_kg']
    h,t=d['tube_height_m'],d['wall_thickness_m']
    span=result['load_geometry']['raised_span_m']; Pe=(mb+mo)*g/2
    xr,xf=(L-span)/2,(L+span)/2
    bar_R=[q*B/2,(Pe+q*B)/2,(Pe+q*B)/2,q*B/2]
    locations=[0.,L/3,2*L/3,L]
    rows,load_rows,caster_rows=[],[],[]
    positions=[(ex,ey) for ex in [-d['payload_offset_x_m'],0.,d['payload_offset_x_m']]
               for ey in [-d['payload_offset_y_m'],0.,d['payload_offset_y_m']]]
    members=result['tables']['members']
    for case,(ex,ey) in enumerate(positions,1):
        case_members=members[members.Case==case].set_index('Member')
        for name in case_members.index:
            if 'rail' in name:
                side=-1 if name=='Left rail' else 1
                loads=[(x,mp*g*(.5+i*ex/span)*(.5+side*ey/B)+ml*g/4)
                       for i,x in [(-1,xr),(1,xf)]]
                loads+=list(zip(locations,bar_R))+[(0.,ma*g/4),(L,ma*g/4)]
                length=L
            else:
                loads=[(B/2,Pe)] if 'Middle' in name else []
                length=B
            direct,xm,xd=independent_beam(length,loads,q,E,I)
            actual=case_members.loc[name,['M','V','Deflection','RA','RB']].to_numpy(dtype=float)
            np.testing.assert_allclose(direct,actual,rtol=1e-9,atol=1e-11)
            stress=np.hypot(direct[0]*h/(2*I),np.sqrt(3)*direct[1]*Q/(2*t*I))
            np.testing.assert_allclose(stress,case_members.loc[name,'Stress bound'],rtol=1e-9)
            rows.append([case,name,*direct,xm,xd,stress,
                         abs(direct[2]-actual[2])*1000,
                         float(np.max(abs(direct-actual)/np.maximum(abs(direct),1e-12)))])
            if case==9 and name=='Right rail':
                load_rows.extend([[x,P] for x,P in loads])
        # Independent corner formula from the overall vertical load and moments.
        centred_weight=(mb+mo+ml+result['metrics']['frame_mass_kg'])*g/4
        for side,name in [(-1,'Left rail'),(1,'Right rail')]:
            for end,key in [(-1,'RA'),(1,'RB')]:
                normal=mp*g*(.5+end*ex/L)*(.5+side*ey/B)+centred_weight
                np.testing.assert_allclose(normal,case_members.loc[name,key],rtol=1e-12)
                caster_rows.append([case,('Rear' if end==-1 else 'Front')+' '+('left' if side==-1 else 'right'),
                                    normal,normal/A/1e6,normal*d['caster_tube_height_m']/(E*A)*1000])
    detailed=pd.DataFrame(rows,columns=['Case','Member','Formula M [N m]','Formula V [N]',
        'Formula sag [m]','Formula RA [N]','Formula RB [N]','x moment [m]','x sag [m]',
        'Formula stress [Pa]','Sag error [mm]','Maximum relative error'])
    caster=pd.DataFrame(caster_rows,columns=['Case','Caster','Normal force [N]','Compression [MPa]','Shortening [mm]'])

    def run(changed): return chassis.calculate(sh,changed,interfaces)
    names={'w':'tube_width_m','h':'tube_height_m','t':'wall_thickness_m','L':'wheelbase_m','B':'track_width_m'}
    metric_keys=['frame_mass_kg','max_stress_MPa','combined_sag_mm','caster_stress_MPa']
    base=np.array([result['metrics'][k] for k in metric_keys])
    changes,elasticity=[],[]
    for short,key in names.items():
        plus,minus=deepcopy(d),deepcopy(d)
        plus[key]*=1.01; minus[key]*=.99
        plus_result,minus_result=run(plus),run(minus)
        plus_y=np.array([plus_result['metrics'][k] for k in metric_keys])
        minus_y=np.array([minus_result['metrics'][k] for k in metric_keys])
        changes.append([short,d[key]*1000,plus[key]*1000,*(plus_y-base),*(100*(plus_y/base-1))])
        elasticity.append([short,*((plus_y-minus_y)/(.02*base))])
    changes=pd.DataFrame(changes,columns=['Variable','Baseline [mm]','Increased [mm]',
        'Mass change [kg]','Stress change [MPa]','Sag change [mm]','Caster stress change [MPa]',
        'Mass change [%]','Stress change [%]','Sag change [%]','Caster stress change [%]'])
    elasticity=pd.DataFrame(elasticity,columns=['Variable','Mass','Stress','Sag','Caster stress'])
    shared=[]
    for owner,key in [('powertrain','battery_mass_kg'),('powertrain','equipment_mass_kg'),('lifter','structural_mass_kg')]:
        changed=deepcopy(interfaces); changed[owner][key]+=1.
        m=chassis.calculate(sh,d,changed)['metrics']
        shared.append([key,m['max_stress_MPa']-base[1],m['combined_sag_mm']-base[2],
                       m['caster_stress_MPa']-base[3],m['max_corner_reaction_N']-result['metrics']['max_corner_reaction_N']])
    return result, {'independent_members':detailed,'caster_cases':caster,
        'worked_right_rail_loads':pd.DataFrame(load_rows,columns=['x [m]','P [N]']),
        'one_percent_sensitivity':changes,'elasticities':elasticity,
        'added_mass_sensitivity':pd.DataFrame(shared,columns=['Added 1 kg to','Stress change [MPa]',
            'Sag change [mm]','Caster stress change [MPa]','Corner reaction change [N]'])}


def verification_groups(result, tables):
    """Present the same four verification groups as the Sprint 2 paper."""
    direct = tables['independent_members'].groupby('Member').max(numeric_only=True)
    actual = result['tables']['members'].groupby('Member').max(numeric_only=True)
    groups = {}
    for title, names in [
        ('Verification 1: Two middle crossbars', ['Middle crossbar 1', 'Middle crossbar 2']),
        ('Verification 2: Right and left rails', ['Right rail', 'Left rail']),
        ('Verification 3: Front and rear crossbars', ['Front crossbar', 'Rear crossbar']),
    ]:
        rows = []
        for name in names:
            a, b = direct.loc[name], actual.loc[name]
            rows.append([name, a['Formula M [N m]'], b['M'],
                         a['Formula sag [m]']*1000, b['Deflection']*1000,
                         a['Formula stress [Pa]']/1e6, b['Stress bound']/1e6,
                         a['Maximum relative error']])
        groups[title] = pd.DataFrame(rows, columns=[
            'Member', 'Formula moment [N m]', 'Python moment [N m]',
            'Formula sag [mm]', 'Python sag [mm]',
            'Formula stress [MPa]', 'Python stress [MPa]', 'Maximum relative error'])
    groups['Caster tubes: combined positive payload offset'] = tables['caster_cases'].query('Case == 9').drop(columns='Case')
    m = result['metrics']
    groups['Verification 4: Overall conclusion'] = pd.DataFrame([
        ['Frame mass including mounts', m['frame_mass_kg'], 'kg'],
        ['Loaded vehicle mass', m['vehicle_mass_kg'], 'kg'],
        ['Maximum frame stress bound (rails)', m['max_stress_MPa'], 'MPa'],
        ['Maximum rail sag', actual.loc[['Left rail', 'Right rail'], 'Deflection'].max()*1000, 'mm'],
        ['Maximum middle-crossbar sag', actual.loc[['Middle crossbar 1', 'Middle crossbar 2'], 'Deflection'].max()*1000, 'mm'],
        ['Maximum end-crossbar sag', actual.loc[['Front crossbar', 'Rear crossbar'], 'Deflection'].max()*1000, 'mm'],
        ['Maximum caster compression', m['caster_stress_MPa'], 'MPa'],
        ['Maximum caster shortening', m['caster_shortening_mm'], 'mm'],
        ['Total displacement upper estimate', m['combined_sag_mm'], 'mm'],
        ['Smallest corner normal force', m['min_corner_reaction_N'], 'N'],
        ['Largest corner normal force', m['max_corner_reaction_N'], 'N'],
        ['Requirements passed', m['requirements_passed'], 'of 12'],
    ], columns=['Quantity', 'Value', 'Unit'])
    return groups


if __name__=='__main__':
    result,tables=build_evidence()
    destination=Path(__file__).resolve().parents[2]/'results/chassis_verification'
    destination.mkdir(parents=True,exist_ok=True)
    for name,table in tables.items(): table.to_csv(destination/(name+'.csv'),index=False)
    (destination/'summary.json').write_text(json.dumps(result['metrics'],indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result['metrics'],indent=2))
    for name in ['one_percent_sensitivity','elasticities','added_mass_sensitivity']:
        print('\n'+name+'\n'+tables[name].to_string(index=False))
    for name, table in verification_groups(result, tables).items():
        print('\n'+name+'\n'+table.to_string(index=False))
    print('\nAll 54 member checks and 36 independent corner-reaction checks passed.')
