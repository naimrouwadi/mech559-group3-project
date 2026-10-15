"""Independent simple formulas and local trend checks; no FEA."""
from copy import deepcopy
import numpy as np
import pandas as pd
from subsystems.chassis.naim import beam, calculate


def simple_checks(config, system):
    result=system['chassis']
    design=config['chassis']
    section=result['section']
    E,I=design['young_modulus_Pa'],section['I']
    L,P,q=1.05,1000.,100.
    rows=[]
    for name,point,uniform in [('Central point load',P,0.),('Uniform load',0.,q),('Point plus uniform load',P,q)]:
        exact=np.array([point*L/4+uniform*L**2/8,(point+uniform*L)/2,
                        point*L**3/(48*E*I)+5*uniform*L**4/(384*E*I),
                        (point+uniform*L)/2,(point+uniform*L)/2])
        actual=np.array(beam(L,[(L/2,point)] if point else [],uniform,E,I)[:5])
        np.testing.assert_allclose(actual,exact,rtol=1e-10,atol=1e-12)
        rows.append([name,exact[0],actual[0],exact[2]*1000,actual[2]*1000])
    np.testing.assert_allclose(beam(L,[],0,E,I)[:5],0,atol=1e-14)
    np.testing.assert_allclose(beam(L,[(0,P)],0,E,I)[:5],[0,0,0,P,0],atol=1e-12)
    benchmarks=pd.DataFrame(rows,columns=['Case','Formula moment [N m]','Code moment [N m]',
                                         'Formula sag [mm]','Code sag [mm]'])
    B=design['track_width_m']
    pwr=system['interfaces']['powertrain']
    load=(pwr['battery_mass_kg']+pwr['equipment_mass_kg'])*config['shared']['gravity_m_s2']/2
    q=section['q']
    reaction=(load+q*B)/2
    moment=load*B/4+q*B**2/8
    sag=load*B**3/(48*E*I)+5*q*B**4/(384*E*I)
    stress=np.hypot(moment*design['tube_height_m']/(2*I),
                    np.sqrt(3)*reaction*section['Q']/(2*design['wall_thickness_m']*I))
    reference=np.array([moment,reaction,sag,reaction,reaction,stress])
    members=result['tables']['members']
    bars=members.loc[members.Member.isin(['Middle crossbar 1','Middle crossbar 2']),
                     ['M','V','Deflection','RA','RB','Stress bound']]
    np.testing.assert_allclose(bars.to_numpy(),np.tile(reference,(len(bars),1)),rtol=1e-10,atol=1e-12)
    scale=np.array([1,1,1000,1,1,1e-6])
    hand=pd.DataFrame({'Quantity':['Peak moment','Peak shear','Maximum sag','Left reaction','Right reaction','Combined stress bound'],
                       'Direct formula':reference*scale,'Python':bars.iloc[0].to_numpy()*scale,
                       'Unit':['N m','N','mm','N','N','MPa']})
    assert (result['tables']['equilibrium']['Result']=='Pass').all()
    left=members.loc[(members.Case==1)&(members.Member=='Left rail'),['M','V','Deflection','RA','RB']]
    right=members.loc[(members.Case==3)&(members.Member=='Right rail'),['M','V','Deflection','RA','RB']]
    np.testing.assert_allclose(left.to_numpy(),right.to_numpy(),rtol=1e-10,atol=1e-9)
    changes=[]
    for owner,key in [('powertrain','battery_mass_kg'),('lifter','structural_mass_kg'),('powertrain','equipment_mass_kg')]:
        interface=deepcopy(system['interfaces'])
        interface[owner][key]+=1.
        changed=calculate(config['shared'],design,interface)
        delta=changed['metrics']['vehicle_mass_kg']-result['metrics']['vehicle_mass_kg']
        np.testing.assert_allclose(delta,1.,rtol=1e-11)
        stress_change=changed['metrics']['max_stress_MPa']-result['metrics']['max_stress_MPa']
        sag_change=changed['metrics']['combined_sag_mm']-result['metrics']['combined_sag_mm']
        assert stress_change>0 and sag_change>0
        changes.append([key,1.,delta,stress_change,sag_change])
    response=pd.DataFrame(changes,columns=['Input','Added mass [kg]','Vehicle mass change [kg]',
                                          'Stress change [MPa]','Sag change [mm]'])
    return {'beam_benchmarks':benchmarks,'crossbar_hand_check':hand,'interface_response':response}


def local_monotonicity(config, interfaces):
    """Vary chassis dimensions only; hold the partner outputs and all other inputs fixed.

    Report +, - or blank only when forward/backward/central signs agree at all
    four step sizes. An invalid perturbation or inconsistent sign is reported
    as unavailable, rather than being mislabeled as a blank (zero dependence).
    """
    names=['tube_width_m','tube_height_m','wall_thickness_m','wheelbase_m','track_width_m']
    base=calculate(config['shared'],config['chassis'],interfaces)['residuals']
    scale=np.array([21.,100e6,.002,.12,10.,10.,.4,3000.,.7,1.,.05,.1,100e6])
    def signs(v):
        return np.where(abs(v)<1e-8,0,np.sign(v)).astype(int)
    reference=None
    try:
        for step in [1e-2,1e-3,1e-4,1e-5]:
            forward,backward=[],[]
            for name in names:
                plus,minus=deepcopy(config['chassis']),deepcopy(config['chassis'])
                plus[name]*=1+step
                minus[name]*=1-step
                f=calculate(config['shared'],plus,interfaces)['residuals']
                b=calculate(config['shared'],minus,interfaces)['residuals']
                forward.append((f-base)/(step*scale))
                backward.append((base-b)/(step*scale))
            f,b=np.array(forward).T,np.array(backward).T
            central=signs((f+b)/2)
            if reference is None:
                reference=central
            if not all(np.array_equal(s,reference) for s in [central,signs(f),signs(b)]):
                return None,'Signs change with perturbation direction or size at this design; no single local-sign table is claimed.'
    except (ValueError,AssertionError) as exc:
        return None,f'Perturbations leave the model domain: {exc}'
    table=pd.DataFrame(np.where(reference>0,'+',np.where(reference<0,'-','')),
                       index=['Mass']+[f'g{i}' for i in range(1,13)],columns=['w','h','t','L','B'])
    table.index.name='Response'
    return table,'Verified at relative steps 0.01, 0.001, 0.0001 and 0.00001, with partner outputs fixed.'
