"""MECH 559 | Naim El Rouwadi | Chassis optimization.

Standalone file: contains the analytical model, fixed inputs, scaled six-start
SLSQP solver, independent verification, active constraints and sensitivity tools.
Only standard third-party Python packages are required; no project-code imports.

    python chassis.py
    python chassis.py --starts 1 --verify
    python chassis.py --check-only
    python chassis.py --compare-optimizers
    python chassis.py --sensitivity --plan data/sample_plan.csv

SLSQP uses gradient-based quadratic subproblems and a line search. trust-constr
uses a trust region with an inequality barrier and approximate curvature.
--compare-optimizers runs both on the same six starts and original problem;
it saves every returned result, including failures, without polishing.

The default runs six fresh optimizations. The optional full sensitivity study
reoptimizes all 217 saved scenarios and can take substantially longer.
"""


from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

VARIABLES = ['w', 'h', 't', 'L', 'B']
DESIGN_KEYS = ['tube_width_m', 'tube_height_m', 'wall_thickness_m', 'wheelbase_m', 'track_width_m']
# Track search floor only; actual component fit remains to be validated.
LOWER_MM = np.array([20., 40., 2., 900., 400.])
UPPER_MM = np.array([80., 150., 6., 1200., 850.])
FEASIBILITY_TOL = 1e-8
ACTIVITY_TOL = 1e-5


BASELINE_INPUTS = {'shared': {'payload_mass_kg': 500.0,
            'gravity_m_s2': 9.81,
            'ground_clearance_m': 0.12,
            'pallet_underside_m': 0.4,
            'entry_gap_m': 0.02,
            'payload_cg_height_m': 1.18,
            'wheel_mass_kg': 14.0,
            'wheel_cg_height_m': 0.075},
 'chassis': {'tube_width_m': 0.05,
             'tube_height_m': 0.1,
             'wall_thickness_m': 0.004,
             'wheelbase_m': 1.05,
             'track_width_m': 0.7,
             'density_kg_m3': 2710.0,
             'young_modulus_Pa': 69000000000.0,
             'effective_yield_Pa': 100000000.0,
             'strength_factor': 1.5,
             'bracket_mass_kg': 6.0,
             'payload_offset_x_m': 0.1,
             'payload_offset_y_m': 0.08,
             'deflection_limit_m': 0.002,
             'impact_vertical_multiplier': 1.5,
             # Caster contact reserve and optional drive-wheel preload.
             # Friction 0.0 = preload off; the friction-consistent value (0.6) has no
             # feasible design inside the bounds while every caster must stay loaded.
             'drive_friction_coefficient': 0.0,
             'minimum_caster_load_N': 150.0,
             'minimum_ground_gap_m': 0.03,
             'minimum_inside_m': 0.01,
             'caster_tube_height_m': 0.02,
             'battery_cg_height_m': 0.17,
             'equipment_cg_height_m': 0.23,
             'stability_factor': 1.5,
             'tube_price_USD_kg': 8.0,
             'material_use_fraction': 0.85,
             'cost_limit_USD': 3000.0},
 'assumed_partner_values': {'powertrain': {'battery_mass_kg': 21.875,
                                           'equipment_mass_kg': 40.57142857142857,
                                           'braking_accel_m_s2': 1.5,
                                           'turning_accel_m_s2': 1.0},
                            'lifter': {'structural_mass_kg': 48.19962249245495,
                                       'lowered_height_m': 0.1483963474507401,
                                       'raised_height_m': 0.21,
                                       'arm_length_m': 0.75,
                                       'arm_depth_m': 0.05,
                                       'plate_thickness_m': 0.02}}}

# Stored regression target only; the optimization solves for its own design.
REFERENCE_DESIGN_MM = np.array([34.472944182310755, 72.0354470946139, 2.0, 900.0, 533.8465375847222])


# === ANALYTICAL MECHANICS: COMBINED MANEUVERS AND BUMP ===
"""Analytical six-member chassis: height compensation and 90 operating cases.

Braking and turning forces enter at the middle drive mounts. The four corner
casters remain the vertical supports. Turning roll transfer uses a vertical
force pair at mid-wheelbase; lateral beam arms transfer moments at that station.
Both bending planes, axial force, vertical couples and support bending are
included. A separate 1.5x vertical equivalent-static bump checks strength,
clearance and contact; the service sag limit covers the 81 normal cases only.
Every caster must keep a minimum contact force in all 90 cases.
"""
from math import sqrt, pi
import numpy as np
import pandas as pd

MODEL_REVISION = 'four-caster-contact-reserve-v6'
MEMBERS = ['Left rail','Right rail','Rear crossbar','Middle crossbar 1',
           'Middle crossbar 2','Front crossbar']


def beam(span, loads, q, E, I, couples=()):
    """Exact simply-supported Euler--Bernoulli beam, signed forces/couples.

    Positive P is downward. Positive C raises RA and reduces RB by C/span.
    Tuple: |M|max, |V|max, |v|max, RA, RB, force error, moment error.
    """
    loads=tuple((float(a),float(P)) for a,P in loads if P != 0)
    couples=tuple((float(a),float(C)) for a,C in couples if C != 0)
    RA=q*span/2+sum(P*(span-a)/span for a,P in loads)+sum(C for a,C in couples)/span
    RB=q*span+sum(P for a,P in loads)-RA
    c1=-(RA*span**3/6-q*span**4/24-sum(P*(span-a)**3/6 for a,P in loads)
         -sum(C*(span-a)**2/2 for a,C in couples))/span
    breaks=sorted({0.,span,*[a for a,P in loads if 0<a<span],
                   *[a for a,C in couples if 0<a<span]})
    mm=vv=dd=0.
    for left,right in zip(breaks[:-1],breaks[1:]):
        ps=[(a,P) for a,P in loads if a<=left]
        cs=[(a,C) for a,C in couples if a<=left]
        p0=sum(P for a,P in ps); p1=sum(P*a for a,P in ps)
        c0=sum(C for a,C in cs)
        a2=-q/2; a1=RA-p0; a0=p1-c0
        points=[left,right]
        if q and left<a1/q<right: points.append(a1/q)
        mm=max(mm,max(abs((a2*u+a1)*u+a0) for u in points))
        vv=max(vv,abs(a1-q*left),abs(a1-q*right))
        coeff=np.trim_zeros(np.array([-q/6,(RA-p0)/2,p1-c0,
                         c1-sum(P*a*a/2 for a,P in ps)+sum(C*a for a,C in cs)]),'f')
        roots=np.roots(coeff) if len(coeff)>1 else []
        points=[left,right]+[float(z.real) for z in roots
                             if abs(z.imag)<1e-8 and left<z.real<right]
        for u in points:
            v=(RA*u**3/6-q*u**4/24+c1*u-sum(P*(u-a)**3/6 for a,P in ps)
               -sum(C*(u-a)**2/2 for a,C in cs))/(E*I)
            dd=max(dd,abs(v))
    return (mm,vv,dd,RA,RB,abs(RA+RB-q*span-sum(P for a,P in loads)),
            abs(RB*span-q*span**2/2-sum(P*a for a,P in loads)+sum(C for a,C in couples)))


def displacement_at(u, span, loads, q, E, I, couples=()):
    RA=q*span/2+sum(P*(span-a)/span for a,P in loads)+sum(C for a,C in couples)/span
    c1=-(RA*span**3/6-q*span**4/24-sum(P*(span-a)**3/6 for a,P in loads)
         -sum(C*(span-a)**2/2 for a,C in couples))/span
    return (RA*u**3/6-q*u**4/24+c1*u-sum(P*max(u-a,0.)**3/6 for a,P in loads)
            -sum(C*max(u-a,0.)**2/2 for a,C in couples))/(E*I)


def center_supported_beam(span, loads, q, E, I):
    """Two beam arms with lateral displacement/rotation referenced at midspan.

    The ideal frame connection transfers each arm's root bending moment.
    This is a member-level load-transfer model, not a wheel-joint stiffness solve.
    End lateral forces are zero; root force and moment balance the applied loads.
    """
    center=span/2; peaks=[]
    for reflect in [False,True]:
        arm=[(span-a if reflect else a,P) for a,P in loads
             if (a>center if reflect else a<center) and P!=0]
        ell=center
        c1=q*ell**3/6+sum(P*(ell-a)**2/2 for a,P in arm)
        c0=q*ell**4/24+sum(P*(ell-a)**3/6 for a,P in arm)-c1*ell
        breaks=sorted({0.,ell,*[a for a,P in arm if 0<a<ell]})
        mm=vv=dd=0.
        for left,right in zip(breaks[:-1],breaks[1:]):
            ps=[(a,P) for a,P in arm if a<=left]
            p0=sum(P for a,P in ps);p1=sum(P*a for a,P in ps)
            points=[left,right]
            if q and left < -p0/q < right:points.append(-p0/q)
            mm=max(mm,*[abs(-q*x*x/2-sum(P*(x-a) for a,P in ps)) for x in points])
            vv=max(vv,abs(-q*left-p0),abs(-q*right-p0))
            poly=np.trim_zeros(np.array([-q/6,-p0/2,p1,c1-sum(P*a*a/2 for a,P in ps)]),'f')
            roots=np.roots(poly) if len(poly)>1 else []
            points=[left,right]+[float(z.real) for z in roots if abs(z.imag)<1e-8 and left<z.real<right]
            for x in points:
                val=(-q*x**4/24-sum(P*(x-a)**3/6 for a,P in ps)+c1*x+c0)/(E*I)
                dd=max(dd,abs(val))
        peaks.append((mm,vv,dd))
    return (*np.max(peaks,axis=0),0.,0.,0.,0.)


def axial_peak(span, loads, q=0.):
    pts=sorted({0.,span,*[a for a,P in loads]})
    return max([0.]+[abs(q*u+sum(P for a,P in loads if a<u)) for u in pts]
               +[abs(q*u+sum(P for a,P in loads if a<=u)) for u in pts])


def drive_preload(design, power, total_mass):
    """Spring preload per drive wheel so friction can carry braking + turning.

    2*mu*N_d >= m_total*sqrt(ax^2 + ay^2). Zero friction input switches it off.
    """
    mu_f = design.get('drive_friction_coefficient', 0.)
    if not mu_f: return 0.
    return total_mass*sqrt(power['braking_accel_m_s2']**2+power['turning_accel_m_s2']**2)/(2*mu_f)


def operating_conditions(design, power):
    """Ten labeled conditions, each evaluated at nine payload positions."""
    ax, ay = power['braking_accel_m_s2'], power['turning_accel_m_s2']
    rows = [('Static', 'Static', 0., 0., 1., True),
            ('Brake +x', 'Braking', ax, 0., 1., True),
            ('Brake -x', 'Braking', -ax, 0., 1., True),
            ('Turn +y', 'Turning', 0., ay, 1., True),
            ('Turn -y', 'Turning', 0., -ay, 1., True)]
    for sx in [1, -1]:
        for sy in [1, -1]:
            rows.append((f'Brake {sx:+d}x + turn {sy:+d}y', 'Combined', sx*ax, sy*ay, 1., True))
    rows.append(('Vertical bump', 'Impact', 0., 0., design.get('impact_vertical_multiplier', 1.5), False))
    return rows


def calculate(shared, design, interfaces):
    s,d=shared,design; power,lift=interfaces['powertrain'],interfaces['lifter']
    w,h,t,L,B=(d[k] for k in ['tube_width_m','tube_height_m','wall_thickness_m','wheelbase_m','track_width_m'])
    E,rho,g=d['young_modulus_Pa'],d['density_kg_m3'],s['gravity_m_s2']
    if min(w,h,t,L,B)<=0 or 2*t>=min(w,h): raise ValueError('Invalid tube/domain')
    A=w*h-(w-2*t)*(h-2*t)
    I=(w*h**3-(w-2*t)*(h-2*t)**3)/12
    J=(h*w**3-(h-2*t)*(w-2*t)**3)/12 # weak-axis second moment, NOT torsion constant
    Q=(w*h*h-(w-2*t)*(h-2*t)**2)/8
    Qw=(h*w*w-(h-2*t)*(w-2*t)**2)/8
    extension=max(0.,.100-h)
    Hs=d['caster_tube_height_m']+extension
    cg=s['ground_clearance_m']+extension
    ztop=cg+h; zref=cg+h/2
    extra=4*rho*A*extension
    zextra=s['ground_clearance_m']+extension/2
    allowance=d['bracket_mass_kg']+extra
    tube_mass=rho*A*(2*L+4*B)
    mf=tube_mass+allowance
    mp,mu=s['payload_mass_kg'],s['wheel_mass_kg']
    mb,mo,ml=power['battery_mass_kg'],power['equipment_mass_kg'],lift['structural_mass_kg']
    sprung=mf+mp+mb+mo+ml; total=sprung+mu
    Nd=drive_preload(d,power,total)            # upward force on each rail at L/2
    reserve=d.get('minimum_caster_load_N',0.)  # required caster contact force
    # Partner CGs retain their baseline offsets from the chassis top; payload
    # uses the prescribed absolute CG envelope, as in the approved model.
    zb=d['battery_cg_height_m']+(ztop-.220)
    zo=d['equipment_cg_height_m']+(ztop-.220)
    zl=ztop+lift['raised_height_m']/2; zp=s['payload_cg_height_m']; zu=s['wheel_cg_height_m']
    mass_z=(tube_mass+d['bracket_mass_kg'])*zref+extra*zextra+mp*zp+mb*zb+mo*zo+ml*zl+mu*zu
    zcg=mass_z/total
    rise=lift['raised_height_m']-lift['arm_depth_m']-lift['plate_thickness_m']
    mountspan=sqrt(lift['arm_length_m']**2-rise**2)
    rear=(L-mountspan)/2; mountx=[rear,rear+mountspan]; barx=[0.,L/3,2*L/3,L]
    if rear<0: raise ValueError('Lifter span exceeds chassis length')
    q=rho*A*g; qa=rho*A
    allow=d['effective_yield_Pa']/d['strength_factor']
    exm,eym=d['payload_offset_x_m'],d['payload_offset_y_m']
    operations=operating_conditions(d,power)
    member_rows=[]; case_rows=[]; support_rows=[]; beam_inputs=[]; balance=[]
    lam=2*Hs/sqrt(min(I,J)/A) # conservative cantilever effective length
    Sy=d['effective_yield_Pa']; transition=sqrt(2*pi*pi*E/Sy)
    pcr=(pi*pi*E*A/lam**2 if lam>=transition else A*(Sy-Sy**2*lam**2/(4*pi*pi*E)))
    case=0
    for op,family,ax,ay,kz,service in operations:
      ge=kz*g; q=qa*ge
      for ex in [-exm,0.,exm]:
       for ey in [-eym,0.,eym]:
        case+=1
        # Inertial moments are applied through the actual pair of lifter mounts;
        # physical CG offsets are never overwritten for the tipping checks.
        pv=[[],[]]; horizontal_x=[[],[]]; horizontal_y=[[],[]]
        for side,signy in enumerate([-1,1]):
          for signx,xx in zip([-1,1],mountx):
            fx,fy=.5+signx*ex/mountspan,.5+signy*ey/B
            # Linear signed superposition: gravity once; no artificial ax*ay product.
            P=mp*ge*fx*fy+ml*ge/4
            P-=signx*ax/mountspan*(mp*(zp-zref)*fy+ml*(zl-zref)/2)
            P-=signy*ay/B*(mp*(zp-zref)*fx+ml*(zl-zref)/2)
            pv[side].append((xx,P))
            mpart=mp*(.5+signx*ex/mountspan)*(.5+signy*ey/B)+ml/4
            horizontal_x[side].append((xx,mpart*ax))
            horizontal_y[side].append((xx,mpart*ay))
        bars=[]; bar_horizontal=[]; bar_masses=[]
        for j,xx in enumerate(barx):
            component_mass=(mb+mo)/2 if j in [1,2] else 0.
            bar_masses.append(component_mass+qa*B)
            # Longitudinal overturning of equipment is transmitted between
            # its two real crossbars; transverse overturning is a point couple.
            signx=-1 if j==1 else 1
            P=component_mass*ge
            if j in [1,2]: P-=signx*ax*(mb*(zb-zref)+mo*(zo-zref))/(L/3)
            loads=[(B/2,P)] if j in [1,2] else []
            couples=[(B/2,ay*(mb*(zb-zref)+mo*(zo-zref))/2)] if j in [1,2] else []
            wh=beam(B,[(B/2,component_mass*ax)] if component_mass else [],qa*ax,E,J)
            bar_horizontal.append(wh)
            bars.append([loads,couples])
            for side in [0,1]:
                horizontal_x[side].append((xx,wh[3+side]))
                horizontal_y[side].append((xx,bar_masses[-1]*ay/2))
        weak_rails=[]; drive=[]
        for side in [0,1]:
            horizontal_x[side]+=[(0.,allowance*ax/4),(L,allowance*ax/4)]
            horizontal_y[side]+=[(0.,allowance*ay/4),(L,allowance*ay/4)]
            weak_rails.append(center_supported_beam(L,horizontal_y[side],qa*ay,E,J) if ay else (0.,)*7)
            drive.append(sum(P for xx,P in horizontal_x[side])+qa*ax*L)
        # Turning reaction at the middle drives. Transfer its ground-to-frame
        # roll moment as a zero-net vertical force pair between the rails.
        # The existing extra-support and wheel-inertia moment terms are retained.
        lateral_drive=[sum(P for xx,P in horizontal_y[side])+qa*ay*L for side in [0,1]]
        drive_roll=sum(lateral_drive)*zref+extra*ay*(zextra-zref)+mu*ay*zu
        bar_results=[]
        for j,(loads,couples) in enumerate(bars):
            strong=beam(B,loads,q,E,I,couples)
            weak=bar_horizontal[j]
            axial=abs(ay)*(bar_masses[j]/2)
            bar_results.append((strong,weak,axial))
        rails=[]; mount_sag=0.
        for side in [0,1]:
            loads=pv[side]+[(xx,bar_results[j][0][3+side]) for j,xx in enumerate(barx)]
            loads +=[(0.,allowance*ge/4),(L,allowance*ge/4)]
            loads +=[(L/2,(1 if side==0 else -1)*drive_roll/B)]
            loads +=[(L/2,-Nd)]
            couples=[]
            if ax:
                couples=[(L/2,drive[side]*zref+mu/2*ax*zu),
                         (0.,extra/4*ax*(zextra-zref)),(L,extra/4*ax*(zextra-zref))]
            strong=beam(L,loads,q,E,I,couples)
            axial=axial_peak(L,horizontal_x[side]+[(L/2,-drive[side])],qa*ax) if ax else 0.
            rails.append((strong,weak_rails[side],axial))
            for xx in mountx: mount_sag=max(mount_sag,abs(displacement_at(xx,L,loads,q,E,I,couples)))
            beam_inputs.append(dict(Case=case,Member=MEMBERS[side],span=L,loads=loads,q=q,couples=couples,
                                    horizontal_loads=horizontal_y[side] if ay else [],horizontal_q=qa*ay,axial=axial,horizontal_support='middle'))
        for j,(loads,couples) in enumerate(bars):
            beam_inputs.append(dict(Case=case,Member=MEMBERS[j+2],span=B,loads=loads,q=q,couples=couples,
                horizontal_loads=[(B/2,((mb+mo)/2)*ax)] if j in [1,2] else [],horizontal_q=qa*ax,
                axial=bar_results[j][2]))
        results=rails+bar_results
        stresses=[]
        for name,(st,wh,N) in zip(MEMBERS,results):
            normal=st[0]*h/(2*I)+wh[0]*w/(2*J)+N/A
            tau1=st[1]*Q/(I*2*t);tau2=wh[1]*Qw/(J*2*t)
            stress=sqrt(normal**2+3*(tau1*tau1+tau2*tau2));stresses.append(stress)
            member_rows.append([case,op,ex*1000,ey*1000,name,*st,wh[0],wh[1],wh[2],N,normal,tau1,tau2,stress])
        corners=[rails[side][0][3+end] for end in [0,1] for side in [0,1]]
        caster_demands=[];ratios=[];shorten=[]
        for end in [0,1]:
          for side in [0,1]:
            R=rails[side][0][3+end]; H=0.
            M=0.
            sigma=sqrt((abs(R)/A+abs(M)*w/(2*J))**2+3*(H*Qw/(J*2*t))**2)
            buck=d['strength_factor']*max(R,0)/pcr
            caster_demands.append(max(sigma,allow*buck));ratios.append(buck);shorten.append(max(R,0)*Hs/(E*A))
            support_rows.append([case,op,end,side,R,H,M,R/A/1e6,sigma/1e6,buck,shorten[-1]*1000,R+mu*ge/4])
        delta=max(st[0][2] for st in rails)+max(st[0][2] for st in bar_results)+max(shorten)
        mount_sag+=max(shorten)
        lateral=max(st[1][2] for st in rails)+max(st[1][2] for st in bar_results)
        case_rows.append([case,op,ax,ay,ex*1000,ey*1000,max(stresses)/1e6,delta*1000,min(corners),max(corners),
                          max(caster_demands)/1e6,max(ratios),mount_sag*1000,lateral*1000,family,kz,service])
        fx=sum(corners)+2*Nd-sprung*ge
        mx=sum(corners[end*2+1]*B/2-corners[end*2]*B/2 for end in [0,1])-mp*ge*ey+ay*mass_z
        my=(corners[2]+corners[3])*L+Nd*L-sprung*ge*L/2-mp*ge*ex+ax*mass_z
        for name,err,unit in [('Supported weight',fx,'N'),('Roll moment',mx,'N m'),('Pitch moment',my,'N m')]:
            balance.append([case,op,name,abs(err),1e-6,unit,'Pass' if abs(err)<1e-6 else 'Fail'])
    members=pd.DataFrame(member_rows,columns=['Case','Operation','ex [mm]','ey [mm]','Member','M','V','Deflection','RA','RB','Force error','Moment error',
        'Weak moment','Weak shear','Lateral deflection','Axial force','Bending','Shear','Weak shear stress','Stress bound'])
    cases=pd.DataFrame(case_rows,columns=['Case','Operation','ax','ay','ex [mm]','ey [mm]','Stress bound [MPa]','Deflection bound [mm]',
        'Smallest support [N]','Largest support [N]','Caster strength demand [MPa]','Caster buckling utilization','Mount sag [mm]','Lateral displacement estimate [mm]','Family','Vertical multiplier','Service sag checked'])
    supports=pd.DataFrame(support_rows,columns=['Case','Operation','End','Side','Vertical [N]','Lateral [N]','Bending moment [Nm]',
        'Compression [MPa]','Combined stress [MPa]','Buckling utilization','Shortening [mm]','Wheel normal [N]'])
    equilibrium=pd.DataFrame(balance,columns=['Case','Operation','Verification','Error','Tolerance','Unit','Result'])
    if not equilibrium.Result.eq('Pass').all(): raise AssertionError(equilibrium.loc[equilibrium.Result.ne('Pass')].to_string())
    normal=cases.loc[cases['Service sag checked']]
    bump=cases.loc[cases.Family.eq('Impact')]
    stress=cases['Stress bound [MPa]'].max()*1e6
    delta=normal['Deflection bound [mm]'].max()/1000
    delta_all=cases['Deflection bound [mm]'].max()/1000
    wheel_min=supports['Wheel normal [N]'].min()
    Rmax=cases['Largest support [N]'].max();Rmin=cases['Smallest support [N]'].min()
    caster=cases['Caster strength demand [MPa]'].max()*1e6
    cost=d['tube_price_USD_kg']*(tube_mass+extra)/d['material_use_fraction']
    xcg,ycg=mp*exm/total,mp*eym/total
    checks=pd.DataFrame([
        ['Frame combined stress',stress/1e6,'<=',allow/1e6,'MPa'],['Normal-operation sag bound',delta*1000,'<=',d['deflection_limit_m']*1000,'mm'],
        ['Ground gap, all cases',(cg-delta_all)*1000,'>=',d['minimum_ground_gap_m']*1000,'mm'],
        ['Braking stability',d['stability_factor']*power['braking_accel_m_s2']*zcg,'<=',g*(L/2-xcg),'m2/s2'],
        ['Turning stability',d['stability_factor']*power['turning_accel_m_s2']*zcg,'<=',g*(B/2-ycg),'m2/s2'],
        ['Pallet entry',(ztop+lift['lowered_height_m']+s['entry_gap_m'])*1000,'<=',s['pallet_underside_m']*1000,'mm'],
        ['Tube material cost',cost,'<=',d['cost_limit_USD'],'USD'],['Lateral payload offset',2*eym*1000,'<=',B*1000,'mm'],
        ['Longitudinal payload offset',2*exm*1000,'<=',L*1000,'mm'],['Inside tube width',(w-2*t)*1000,'>=',d['minimum_inside_m']*1000,'mm'],
        ['Inside tube height',(h-2*t)*1000,'>=',d['minimum_inside_m']*1000,'mm'],['Caster combined strength/buckling',caster/1e6,'<=',allow/1e6,'MPa'],
        ['Minimum ground wheel reaction',wheel_min,'>=',reserve,'N']],
        columns=['Check','Calculated','Required','Limit','Unit'])
    passed=np.where(checks.Required.eq('<='),checks.Calculated<=checks.Limit,checks.Calculated>=checks.Limit)
    residuals=np.array([mf,stress-allow,delta-d['deflection_limit_m'],delta_all+d['minimum_ground_gap_m']-cg,
        d['stability_factor']*power['braking_accel_m_s2']*zcg-g*(L/2-xcg),d['stability_factor']*power['turning_accel_m_s2']*zcg-g*(B/2-ycg),
        ztop+lift['lowered_height_m']+s['entry_gap_m']-s['pallet_underside_m'],cost-d['cost_limit_USD'],2*eym-B,2*exm-L,
        2*t+d['minimum_inside_m']-w,2*t+d['minimum_inside_m']-h,caster-allow,reserve-wheel_min])
    # Use the same stated numerical tolerance as solver acceptance; tiny
    # floating-point residuals at an active constraint are not physical failures.
    passed=residuals[1:] <= FEASIBILITY_TOL*response_scales()
    checks['Result']=np.where(passed,'Pass','Fail')
    metrics=dict(frame_mass_kg=float(mf),vehicle_mass_kg=float(total),max_stress_MPa=float(stress/1e6),combined_sag_mm=float(delta*1000),
        min_corner_reaction_N=float(Rmin),max_corner_reaction_N=float(Rmax),caster_stress_MPa=float(caster/1e6),
        caster_compression_MPa=float(Rmax/A/1e6),caster_shortening_mm=float(supports['Shortening [mm]'].max()),tube_cost_USD=float(cost),
        requirements_passed=int(sum(passed)),requirements_total=13,member_cases=len(members),operating_cases=len(cases),
        support_height_mm=float(Hs*1000),ground_clearance_mm=float(cg*1000),chassis_top_mm=float(ztop*1000),
        extra_support_mass_kg=float(extra),maximum_mount_sag_mm=float(normal['Mount sag [mm]'].max()),
        caster_buckling_utilization=float(cases['Caster buckling utilization'].max()),max_wheel_normal_N=float(supports['Wheel normal [N]'].max()),
        maximum_lateral_displacement_mm=float(cases['Lateral displacement estimate [mm]'].max()),
        maximum_sag_all_cases_mm=float(delta_all*1000),impact_sag_mm=float(bump['Deflection bound [mm]'].max()),
        impact_stress_MPa=float(bump['Stress bound [MPa]'].max()),min_wheel_normal_N=float(wheel_min),
        impact_vertical_multiplier=float(d.get('impact_vertical_multiplier',1.5)),normal_operating_cases=len(normal),
        impact_cases=len(bump),support_cases=len(supports),
        drive_preload_N=float(Nd),minimum_caster_load_N=float(reserve),
        flange_slenderness=float((w-2*t)/t),web_slenderness=float((h-2*t)/t),
        loaded_liftoff_mm=float((ztop+lift['raised_height_m']-s['pallet_underside_m'])*1000-normal['Mount sag [mm]'].max()))
    worst=members.groupby('Member').max(numeric_only=True).reindex(MEMBERS)
    member_summary=pd.DataFrame({'M [N m]':worst.M,'V [N]':worst.V,'Bending [MPa]':worst.Bending/1e6,'Shear [MPa]':worst.Shear/1e6,
        'Stress bound [MPa]':worst['Stress bound']/1e6,'Deflection relative to ends [mm]':worst.Deflection*1000}).reset_index()
    properties=pd.DataFrame([['Tube area',A,'m2'],['Strong second moment',I,'m4'],['Weak second moment',J,'m4'],
        ['Support height',Hs,'m'],['Ground gap',cg,'m'],['Additional support mass',extra,'kg'],['Column critical load',pcr,'N']],columns=['Quantity','Value','Unit'])
    return dict(metrics=metrics,residuals=residuals,section=dict(A=A,I=I,Q=Q,q=qa*g,sigma_allow=allow,I_weak=J,Q_weak=Qw),
        outputs=dict(frame_mass_kg=float(mf),vehicle_mass_kg=float(total),cg_height_m=float(zcg),wheelbase_m=L,track_width_m=B,
            tube_height_m=h,ground_clearance_m=cg,max_deflection_m=float(delta)),
        load_geometry=dict(raised_rise_m=rise,raised_span_m=mountspan,rear_x_m=rear,front_x_m=rear+mountspan,transverse_span_m=B),
        tables=dict(requirements=checks,members=members,cases=cases,member_summary=member_summary,equilibrium=equilibrium,
            properties=properties,supports=supports,
            operating_conditions=pd.DataFrame(operations,columns=['Operation','Family','ax','ay','Vertical multiplier','Service sag checked']).assign(payload_positions=9)),beam_inputs=beam_inputs,
        geometry=dict(support_height_m=Hs,ground_clearance_m=cg,chassis_top_m=ztop,frame_neutral_axis_m=zref,extra_mass_cg_m=zextra),
        operating_load_assumptions='Mid-rail braking and turning reactions; four vertical caster supports; middle lateral moment transfer; unchanged vertical beam model.')


# === VALIDATION AND CALCULATION HELPERS ===
_operating_calculate = calculate

def calculate(shared, design, interfaces):
    """Validate public inputs, then use the combined-maneuver and bump mechanics."""
    height = design['caster_tube_height_m']
    gap = shared['ground_clearance_m']
    if not np.isfinite([height, gap]).all() or not 0 < height < gap:
        raise ValueError('Caster tube height must be positive and smaller than the baseline ground gap.')
    groups = [shared, design, *interfaces.values()]
    if not all(np.isfinite(list(group.values())).all() for group in groups):
        raise ValueError('All numerical inputs must be finite.')
    for key in ['young_modulus_Pa', 'density_kg_m3', 'effective_yield_Pa', 'strength_factor',
                'material_use_fraction', 'deflection_limit_m']:
        if design[key] <= 0:
            raise ValueError(f'{key} must be positive.')
    if shared['gravity_m_s2'] <= 0 or shared['payload_mass_kg'] < 0:
        raise ValueError('Gravity must be positive and payload mass non-negative.')
    if design.get('impact_vertical_multiplier',1.5)<1:
        raise ValueError('Impact vertical multiplier must be at least one.')
    lift = interfaces['lifter']
    rise = lift['raised_height_m'] - lift['arm_depth_m'] - lift['plate_thickness_m']
    if not 0 <= rise < lift['arm_length_m']:
        raise ValueError('Raised lifter geometry is outside its analytical domain.')
    if 2*abs(design['payload_offset_x_m']) > np.sqrt(lift['arm_length_m']**2-rise**2):
        raise ValueError('Payload offset exceeds the lifter support span.')
    if 2*abs(design['payload_offset_y_m']) > design['track_width_m']:
        raise ValueError('Payload offset exceeds the rail spacing.')
    return _operating_calculate(shared, design, interfaces)

def config_for(design_mm=None):
    config = deepcopy(BASELINE_INPUTS)
    if design_mm is not None:
        x = np.asarray(design_mm, dtype=float)
        if x.shape != (5,) or not np.isfinite(x).all():
            raise ValueError('Use five finite dimensions [w,h,t,L,B] in millimetres.')
        config['chassis'].update(zip(DESIGN_KEYS, x / 1000.))
    return config

def evaluate_design(design_mm=None):
    c = config_for(design_mm)
    return calculate(c['shared'], c['chassis'], c['assumed_partner_values'])


def response_scales():
    s, d = BASELINE_INPUTS['shared'], BASELINE_INPUTS['chassis']
    allowable = d['effective_yield_Pa']/d['strength_factor']
    return np.array([allowable, d['deflection_limit_m'], s['ground_clearance_m']-d['minimum_ground_gap_m'],
        s['gravity_m_s2']*d['wheelbase_m']/2, s['gravity_m_s2']*d['track_width_m']/2,
        s['pallet_underside_m'], d['cost_limit_USD'], d['track_width_m'], d['wheelbase_m'],
        d['tube_width_m'], d['tube_height_m'], allowable, 1500.])


def operating_envelopes(result):
    return result['tables']['cases'].groupby('Operation', sort=False)[
        ['Stress bound [MPa]', 'Deflection bound [mm]', 'Largest support [N]', 'Mount sag [mm]']].max().reset_index()


def comparison_table(result=None):
    base = evaluate_design()['metrics']
    new = (evaluate_design(REFERENCE_DESIGN_MM) if result is None else result)['metrics']
    keys = ['frame_mass_kg', 'max_stress_MPa', 'combined_sag_mm', 'support_height_mm',
            'chassis_top_mm', 'maximum_mount_sag_mm', 'max_corner_reaction_N', 'caster_stress_MPa']
    return pd.DataFrame([[k, base[k], new[k]] for k in keys], columns=['Quantity', 'Proposal dimensions, revised loads', 'Revised optimum'])


def local_monotonicity(config, interfaces=None):
    """Local numerical signs; mixed/zero are explicit and no global claim is made."""
    partner = config['assumed_partner_values'] if interfaces is None else interfaces
    base = calculate(config['shared'], config['chassis'], partner)['residuals']
    scale = np.r_[21.084944, response_scales()]
    observed = [[] for _ in DESIGN_KEYS]
    for j, key in enumerate(DESIGN_KEYS):
        for step in [1e-2, 1e-3, 1e-4, 1e-5]:
            plus, minus = deepcopy(config['chassis']), deepcopy(config['chassis'])
            plus[key] *= 1+step; minus[key] *= 1-step
            forward = (calculate(config['shared'], plus, partner)['residuals']-base)/(step*scale)
            backward = (base-calculate(config['shared'], minus, partner)['residuals'])/(step*scale)
            for v in [forward, backward, (forward+backward)/2]:
                observed[j].append(np.where(abs(v)<1e-8, 0, np.sign(v)).astype(int))
    rows = []
    for i, label in enumerate(['Mass']+[f'g{j}' for j in range(1, 14)]):
        signs = []
        for values in observed:
            unique = set(v[i] for v in values)
            signs.append({1: '+', -1: '-', 0: '0'}[next(iter(unique))] if len(unique)==1 else 'mixed')
        rows.append([label, *signs])
    return pd.DataFrame(rows, columns=['Response', *VARIABLES]), (
        'Forward/backward/central signs at relative steps 1e-2 to 1e-5. '
        'Mixed means direction/step-dependent, including the h=100 mm compensation kink. '
        'Perturbations are analytical diagnostics and may lie outside optimizer bounds; '
        'these signs do not prove global monotonicity or global optimality.')


# === SCALED OPTIMIZATION AND PARAMETER STUDY ===
SOLVER_OPTIONS = {'ftol': 1e-10, 'eps': 1e-6, 'maxiter': 200, 'disp': False}
STARTS = [
    ('S1', [50., 100., 4., 1050., 700.]),
    ('S2', [50., 95., 4., 1050., 700.]),
    ('S3', [25., 60., 2.5, 900., 575.]),
    ('S4', [75., 110., 5.5, 1150., 800.]),
    ('S5', [50., 140., 4., 1050., 700.]),
    ('S6', [30., 45., 2.1, 910., 580.]),
]


def evaluate_settings(design_mm, inputs=None):
    """Evaluate the same mechanics with fixed inputs for one parameter scenario."""
    config = deepcopy(BASELINE_INPUTS if inputs is None else inputs)
    x = np.asarray(design_mm, dtype=float)
    if x.shape != (5,) or not np.isfinite(x).all():
        raise ValueError('Expected five finite design coordinates in mm.')
    config['chassis'].update(zip(DESIGN_KEYS, x / 1000.))
    return calculate(config['shared'], config['chassis'], config['assumed_partner_values'])


def constraint_activity(design_mm, inputs=None, lower_mm=None, upper_mm=None):
    """Thirteen engineering inequalities and both sides of all five bounds."""
    lower = LOWER_MM if lower_mm is None else np.asarray(lower_mm, dtype=float)
    upper = UPPER_MM if upper_mm is None else np.asarray(upper_mm, dtype=float)
    result = evaluate_settings(design_mm, inputs)
    normalized = result['residuals'][1:] / response_scales()
    z = (np.asarray(design_mm) - lower) / (upper - lower)
    residuals = np.r_[normalized, -z, z - 1.]
    feasible = np.isfinite(residuals).all() and residuals.max() <= FEASIBILITY_TOL
    labels = ([f'g{i}' for i in range(1, 14)] + [f'{v} lower' for v in VARIABLES]
              + [f'{v} upper' for v in VARIABLES])
    status = ['Violated' if not np.isfinite(v) or v > FEASIBILITY_TOL else
              'Active' if feasible and abs(v) <= ACTIVITY_TOL else 'Inactive' for v in residuals]
    return pd.DataFrame({'Constraint': labels, 'Normalized residual': residuals, 'Status': status})


def solve_optimization(starts=None, inputs=None, lower_mm=None, upper_mm=None,
                       verbose=True, require_all=True):
    """Fresh scaled SLSQP solves; each model call evaluates all 90 load cases.

    The standard run retains the original six starts and S1 primary selection.
    Scenario runs use the same positive reference response/objective scales.
    """
    from scipy.optimize import minimize
    import time

    lower = np.array(LOWER_MM if lower_mm is None else lower_mm, dtype=float)
    upper = np.array(UPPER_MM if upper_mm is None else upper_mm, dtype=float)
    if lower.shape != (5,) or upper.shape != (5,) or not np.isfinite([lower, upper]).all() or np.any(lower >= upper):
        raise ValueError('Provide five finite lower bounds strictly below the upper bounds.')
    fixed_inputs = deepcopy(BASELINE_INPUTS if inputs is None else inputs)
    objective_scale = evaluate_design()['metrics']['frame_mass_kg']
    scales = response_scales()
    chosen_starts = list(STARTS if starts is None else starts)
    if not chosen_starts or len({name for name, _ in chosen_starts}) != len(chosen_starts):
        raise ValueError('Provide at least one starting design with unique run names.')

    @lru_cache(maxsize=256)
    def responses(z_tuple):
        return evaluate_settings(lower + np.asarray(z_tuple) * (upper - lower), fixed_inputs)['residuals']

    def objective(z):
        return responses(tuple(z))[0] / objective_scale

    def inequalities(z):
        return -responses(tuple(z))[1:] / scales

    def max_violation(z, data):
        values = np.r_[data[1:] / scales, -z, z - 1.]
        return max(0., float(values.max())) if np.isfinite(values).all() else float('inf')

    rows, designs, histories = [], {}, []
    for run, x0 in chosen_starts:
        x0 = np.asarray(x0, dtype=float)
        if x0.shape != (5,) or not np.isfinite(x0).all() or np.any(x0 < lower) or np.any(x0 > upper):
            raise ValueError(f'{run}: starting design must be finite and within the current bounds.')
        responses.cache_clear()
        trace = []

        def record(z):
            data = responses(tuple(z))
            trace.append({'run': run, 'iteration': len(trace), 'mass_kg': float(data[0]),
                          'max_violation': max_violation(z, data),
                          **dict(zip(VARIABLES, lower + np.asarray(z) * (upper - lower)))})

        z0 = (x0 - lower) / (upper - lower)
        record(z0)
        start_time = time.perf_counter()
        solution = minimize(objective, z0, method='SLSQP', bounds=[(0., 1.)] * 5,
                            constraints=[{'type': 'ineq', 'fun': inequalities}],
                            options=SOLVER_OPTIONS, callback=record)
        x = lower + solution.x * (upper - lower)
        record(solution.x)
        residual = responses(tuple(solution.x))
        violation = max_violation(solution.x, residual)
        row = {'run': run, 'success': bool(solution.success),
               'accepted': bool(solution.success and violation <= FEASIBILITY_TOL),
               'mass_kg': float(residual[0]), 'iterations': int(solution.nit),
               'model_evaluations': responses.cache_info().misses, 'max_violation': violation,
               'elapsed_seconds': time.perf_counter() - start_time,
               **dict(zip(VARIABLES, x)), 'message': str(solution.message)}
        rows.append(row)
        designs[run] = x
        histories.extend(trace)
        if verbose:
            print(f"{run}: {row['mass_kg']:.9f} kg | {row['iterations']} iterations | "
                  f"violation {violation:.2e} | accepted={row['accepted']}", flush=True)
    runs = pd.DataFrame(rows)
    accepted = runs.loc[runs.accepted]
    if accepted.empty or (require_all and not runs.accepted.all()):
        raise RuntimeError('Requested optimization acceptance checks failed:\n' + runs.to_string(index=False))
    primary = ('S1' if 'S1' in set(accepted.run) else
               accepted.loc[accepted.mass_kg.idxmin(), 'run'])
    return designs[primary], runs, pd.DataFrame(histories)


def run_parameter_study(plan_path, output_dir, limit=None, verbose=True):
    """Re-solve the saved 217-point plan, with the original secondary-start policy.

    The plan is read from CSV so sampling is identical across SciPy versions.
    The original code/data are retained. This function writes only to output_dir.
    A scenario that fails numerical solves is unresolved, not physically infeasible.
    """
    parameter_names = ['payload_kg', 'deflection_limit_mm', 'minimum_length_mm', 'minimum_thickness_mm']
    plan = pd.read_csv(plan_path)
    required = {'scenario', 'kind', 'validate_second_start', *parameter_names}
    if not required.issubset(plan.columns) or plan.scenario.duplicated().any():
        raise ValueError('Sampling plan is missing columns or contains duplicate scenario identifiers.')
    if not np.isfinite(plan[parameter_names].to_numpy(dtype=float)).all():
        raise ValueError('Scenario parameters must be finite.')
    if limit is not None:
        if limit < 1:
            raise ValueError('Scenario limit must be positive.')
        plan = plan.head(limit)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan.to_csv(out / 'sample_plan.csv', index=False)
    collected = []
    for row in plan.to_dict(orient='records'):
        config = deepcopy(BASELINE_INPUTS)
        config['shared']['payload_mass_kg'] = float(row['payload_kg'])
        config['chassis']['deflection_limit_m'] = float(row['deflection_limit_mm']) / 1000.
        lower = LOWER_MM.copy()
        lower[3] = row['minimum_length_mm']
        lower[2] = row['minimum_thickness_mm']
        if np.any(lower >= UPPER_MM):
            raise ValueError(f"Invalid bounds in scenario {row['scenario']}")
        attempts = []
        errors = []

        def attempt(name, start):
            try:
                x, run, history = solve_optimization([(name, np.clip(start, lower, UPPER_MM))],
                    inputs=config, lower_mm=lower, verbose=False, require_all=False)
                attempts.append((x, run.iloc[0].to_dict()))
                history.to_csv(out / (str(row['scenario']) + '_' + name + '_iterations.csv'), index=False)
            except RuntimeError as exc:
                errors.append(str(exc))

        attempt('reference', REFERENCE_DESIGN_MM)
        second = str(row['validate_second_start']).lower() in {'true', '1'}
        if second or not attempts:
            attempt('proposal', [50., 100., 4., 1050., 700.])
        if not attempts:
            attempt('midpoint', (lower + UPPER_MM) / 2.)
        if attempts:
            x, chosen = min(attempts, key=lambda item: item[1]['mass_kg'])
            result = evaluate_settings(x, config)
            activity = constraint_activity(x, config, lower)
            collected.append({**row, 'accepted': True, **result['metrics'], **dict(zip(VARIABLES, x)),
                              'max_normalized_violation': chosen['max_violation'],
                              'active_constraints': ', '.join(activity.loc[activity.Status.eq('Active'), 'Constraint']),
                              'accepted_starts': len(attempts)})
        else:
            collected.append({**row, 'accepted': False, 'reason': 'Unresolved numerical solve'})
        pd.DataFrame(collected).to_csv(out / 'scenario_results.csv', index=False)
        (out / (str(row['scenario']) + '_attempts.json')).write_text(
            json.dumps({'attempts': [a[1] for a in attempts], 'errors': errors}, indent=2), encoding='utf-8')
        if verbose:
            print(f"{len(collected)}/{len(plan)} {row['scenario']}: accepted={bool(attempts)}", flush=True)
    return pd.DataFrame(collected)


# === TWO-OPTIMIZER COMPARISON: SAME PHYSICAL MODEL ===
COMPARISON_OPTIONS = {
    'SLSQP': dict(SOLVER_OPTIONS),
    'trust-constr': {'gtol': 1e-8, 'xtol': 1e-9, 'barrier_tol': 1e-9,
                     'maxiter': 1000, 'initial_tr_radius': .2, 'verbose': 0},
}


def optimizer_comparison_run(method, run, start_mm, verbose=True):
    """Run one method/start without polishing or changing the physical problem.

    All methods use the same five scaled variables, mass scale, thirteen
    normalized inequalities and ten bound sides. SLSQP retains its original
    options. trust-constr uses bounded forward differences of size 1e-6 and
    BFGS curvature updates. Options are deliberately
    method-specific: their stopping criteria and iteration counters differ.
    """
    import time, warnings
    from scipy.optimize import minimize, Bounds, NonlinearConstraint, BFGS
    if method not in COMPARISON_OPTIONS:
        raise ValueError('Choose SLSQP or trust-constr.')
    lower, upper = LOWER_MM.copy(), UPPER_MM.copy()
    x0=np.asarray(start_mm,dtype=float)
    if x0.shape!=(5,) or not np.isfinite(x0).all() or np.any(x0<lower) or np.any(x0>upper):
        raise ValueError('Starting design must have five finite coordinates within the bounds.')
    scales=response_scales();mass_scale=evaluate_design()['metrics']['frame_mass_kg']
    history=[]
    @lru_cache(maxsize=256)
    def response(key):
        return evaluate_design(lower+np.asarray(key)*(upper-lower))['residuals']
    def obj(z):return response(tuple(z))[0]/mass_scale
    def con(z):return -response(tuple(z))[1:]/scales
    def violation(z,values):
        residual=np.r_[values[1:]/scales,-z,z-1.]
        return max(0.,float(residual.max())) if np.isfinite(residual).all() else float('inf')
    def record(z,state=None):
        values=response(tuple(z));calls=response.cache_info().misses
        history.append({'method':method,'run':run,'record':len(history),
                        'model_evaluations':calls,'mass_kg':float(values[0]),
                        'max_violation':violation(z,values),
                        **dict(zip(VARIABLES,lower+np.asarray(z)*(upper-lower)))})
        if verbose and len(history)%50==0:
            print(f'{method} {run}: {calls} model calls, mass {values[0]:.6f} kg, violation {history[-1]["max_violation"]:.2e}',flush=True)
        return False
    @lru_cache(maxsize=32)
    def derivatives(key):
        z=np.array(key);base=response(key);J=np.empty((14,5))
        for j in range(5):
            step=1e-6 if z[j]+1e-6<=1. else -1e-6
            shifted=z.copy();shifted[j]+=step
            J[:,j]=(response(tuple(shifted))-base)/step
        return J
    z0=(x0-lower)/(upper-lower)
    start_time=time.perf_counter();record(z0)
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter('always')
        if method=='trust-constr':
            nonlinear=NonlinearConstraint(con,0.,np.inf,
                jac=lambda z:-derivatives(tuple(z))[1:]/scales[:,None],hess=BFGS())
            sol=minimize(obj,z0,method=method,jac=lambda z:derivatives(tuple(z))[0]/mass_scale,
                hess=BFGS(),bounds=Bounds(np.zeros(5),np.ones(5),keep_feasible=False),
                constraints=[nonlinear],callback=record,options=COMPARISON_OPTIONS[method])
        else:
            sol=minimize(obj,z0,method=method,bounds=[(0.,1.)]*5,
                constraints=[{'type':'ineq','fun':con}],callback=record,options=COMPARISON_OPTIONS[method])
    record(sol.x);elapsed=time.perf_counter()-start_time
    x=lower+sol.x*(upper-lower);raw=response(tuple(sol.x));v=violation(sol.x,raw)
    # Re-evaluate the actual returned vector. Do not round, clip, restart or polish it.
    checked=evaluate_design(x);activity=constraint_activity(x)
    row={'method':method,'run':run,'success':bool(sol.success),'feasible':bool(v<=FEASIBILITY_TOL),
         'accepted':bool(sol.success and v<=FEASIBILITY_TOL),'mass_kg':float(raw[0]),
         'iterations':int(sol.nit) if 'nit' in sol else None,'objective_evaluations':int(sol.nfev),
         'model_evaluations':response.cache_info().misses,'max_violation':v,
         'elapsed_seconds':elapsed,**dict(zip(VARIABLES,x)),
         'normal_sag_mm':checked['metrics']['combined_sag_mm'],
         'stress_MPa':checked['metrics']['max_stress_MPa'],
         'minimum_wheel_normal_N':checked['metrics']['min_wheel_normal_N'],
         'requirements_passed':checked['metrics']['requirements_passed'],
         'active_constraints':', '.join(activity.loc[activity.Status.eq('Active'),'Constraint']),
         'status':int(sol.status),'message':str(sol.message),
         'optimality':float(sol.optimality) if 'optimality' in sol else None,
         'barrier_parameter':float(sol.barrier_parameter) if 'barrier_parameter' in sol else None,
         'warnings':sorted({str(w.message) for w in notices})}
    if verbose:print(f'{method} {run}: {row["mass_kg"]:.9f} kg | accepted={row["accepted"]} | {row["model_evaluations"]} model calls | {row["message"]}',flush=True)
    return row,pd.DataFrame(history)


def optimizer_comparison_summary(runs):
    """One row per method; only accepted solutions enter mass comparisons."""
    accepted=runs.loc[runs.accepted]
    baseline=accepted.loc[accepted.method.eq('SLSQP'),'mass_kg'].min()
    records=[]
    for method in COMPARISON_OPTIONS:
        group=runs.loc[runs.method.eq(method)];valid=group.loc[group.accepted]
        if group.empty:continue
        record={'method':method,'accepted_runs':len(valid),'total_runs':len(group),
                'median_model_evaluations':float(group.model_evaluations.median()),
                'median_elapsed_seconds':float(group.elapsed_seconds.median()),
                'worst_returned_violation':float(group.max_violation.max())}
        if len(valid):
            best=valid.loc[valid.mass_kg.idxmin()]
            record.update(best_run=best.run,best_mass_kg=float(best.mass_kg),
                          largest_accepted_mass_kg=float(valid.mass_kg.max()),
                          difference_from_slsqp_kg=float(best.mass_kg-baseline),
                          **{v:float(best[v]) for v in VARIABLES},
                          active_constraints=best.active_constraints)
        records.append(record)
    return pd.DataFrame(records)


def plot_optimizer_comparison(history, runs):
    """Compare S1 trajectories using actual full-model calls, not unlike iterations."""
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
    colors={'SLSQP':'#245B87','trust-constr':'#16877D'}
    for method,color in colors.items():
        h=history.loc[history.method.eq(method)&history.run.eq('S1')]
        if h.empty:continue
        axes[0].plot(h.model_evaluations,h.mass_kg,label=method,color=color)
        axes[1].semilogy(h.model_evaluations,np.maximum(h.max_violation,1e-12),label=method,color=color)
    axes[1].axhline(FEASIBILITY_TOL,color='#555555',ls='--',label='Acceptance limit')
    for ax in axes:ax.set_xlabel('Full model evaluations (S1 start)');ax.grid(alpha=.18)
    axes[0].set_ylabel('Chassis mass [kg]');axes[1].set_ylabel('Maximum normalized violation')
    axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
    return fig


def compare_optimizers(output_dir, starts=None, methods=None, verbose=True):
    """Fresh comparison, with each run saved immediately and no hidden polishing."""
    import scipy
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    rows=[];traces=[]
    selected=list(STARTS if starts is None else starts)
    for method in (list(COMPARISON_OPTIONS) if methods is None else methods):
        for run,x0 in selected:
            row,trace=optimizer_comparison_run(method,run,x0,verbose)
            rows.append(row);traces.append(trace)
            pd.DataFrame(rows).to_csv(out/'optimizer_runs.csv',index=False)
            pd.concat(traces,ignore_index=True).to_csv(out/'optimizer_history.csv',index=False)
            write_json(out/f'{method}_{run}.json',row)
    runs=pd.DataFrame(rows);history=pd.concat(traces,ignore_index=True)
    summary=optimizer_comparison_summary(runs);summary.to_csv(out/'optimizer_summary.csv',index=False)
    write_json(out/'comparison_metadata.json',{'model_revision':MODEL_REVISION,'scipy_version':scipy.__version__,
        'payload_kg':500.,'fixed_inputs':BASELINE_INPUTS,'options':COMPARISON_OPTIONS,'starting_designs':selected,
        'feasibility_tolerance':FEASIBILITY_TOL,'engineering_constraints':13,'operating_cases':90,
        'lower_mm':LOWER_MM.tolist(),'upper_mm':UPPER_MM.tolist(),'polishing_or_rounding':False,
        'timing_note':'Runs executed sequentially; elapsed time depends on local machine load.'})
    plot_optimizer_comparison(history,runs).savefig(out/'optimizer_comparison.png',dpi=240,bbox_inches='tight')
    return runs,history,summary


# === INDEPENDENT VERIFICATION: TWO AXES AND BUMP ===
"""Independent free-body, signed-beam and stress checks for the operating model.

Loads are rebuilt from masses and geometry, not read from the evaluator's beam
load lists. This verifies the stated idealization; it does not validate the
physical six-wheel force distribution, joints or available traction.
"""
from copy import deepcopy
from math import pi, sqrt
import numpy as np
import pandas as pd


def green(x, L, loads, q, E, I, couples=()):
    v = -q*x*(L**3-2*L*x*x+x**3)/(24*E*I)
    for a, P in loads:
        b = L-a
        if x <= a:
            v -= P*b*x*(L*L-b*b-x*x)/(6*L*E*I)
        else:
            v -= P*a*(L-x)*(L*L-a*a-(L-x)**2)/(6*L*E*I)
    for a, C in couples:
        b = L-a
        if x <= a:
            v -= C*x*(L*L-3*b*b-x*x)/(6*L*E*I)
        else:
            v += C*(L-x)*(L*L-3*a*a-(L-x)**2)/(6*L*E*I)
    return v


def independent_beam(span, loads, q, E, I, couples=()):
    """Global equilibrium/Macaulay moments and closed-form Green displacement."""
    from scipy.optimize import minimize_scalar
    L = span
    rb = (q*L*L/2+sum(a*P for a, P in loads)-sum(C for a, C in couples))/L
    ra = q*L+sum(P for a, P in loads)-rb
    points = sorted({0., L, *[a for a, P in loads], *[a for a, C in couples]})
    m_peak = v_peak = d_peak = 0.
    xm = xd = 0.
    for lo, hi in zip(points[:-1], points[1:]):
        if hi-lo < 1e-14:
            continue
        active_p = [(a, P) for a, P in loads if a <= lo]
        active_c = [(a, C) for a, C in couples if a <= lo]
        shear_zero = (ra-sum(P for a, P in active_p))/q if q else -1.
        candidates = [lo, hi]+([shear_zero] if lo < shear_zero < hi else [])
        for x in candidates:
            m = abs(ra*x-q*x*x/2-sum(P*(x-a) for a, P in active_p)-sum(C for a, C in active_c))
            if m > m_peak:
                m_peak, xm = m, x
            v_peak = max(v_peak, abs(ra-q*x-sum(P for a, P in active_p)))
        edges = np.linspace(lo, hi, 5)
        for a, b in zip(edges[:-1], edges[1:]):
            f = lambda x: -abs(green(x, L, loads, q, E, I, couples))
            solution = minimize_scalar(f, bounds=(a, b), method='bounded', options={'xatol': 1e-13})
            for x in [a, b, solution.x]:
                value = -f(x)
                if value > d_peak:
                    d_peak, xd = value, x
    return np.array([m_peak, v_peak, d_peak, ra, rb]), xm, xd


def independent_center_supported_beam(span, loads, q, E, I):
    """Separate cantilever Green formulas, evaluated from the middle outward."""
    from scipy.optimize import minimize_scalar
    ell=span/2;values=[]
    for side in [-1,1]:
        points=[(abs(a-ell),P) for a,P in loads if side*(a-ell)>0 and P!=0]
        def displacement(x):
            ans=q*x*x*(6*ell*ell-4*ell*x+x*x)/(24*E*I)
            for a,P in points:
                ans+=P*(x*x*(3*a-x) if x<=a else a*a*(3*x-a))/(6*E*I)
            return ans
        # Every physical inertial load on an arm has the sign of ay.
        signs=np.sign([P for _,P in points]+([q] if q else []))
        if len(signs)==0:values.append((0.,0.,0.));continue
        if np.all(signs==signs[0]):
            values.append((abs(sum(P*a for a,P in points)+q*ell*ell/2),
                           abs(sum(P for a,P in points)+q*ell),abs(displacement(ell))))
            continue
        # General signed-force check for manufactured verification cases.
        breaks=sorted({0.,ell,*[a for a,P in points]});mm=vv=dd=0.
        for lo,hi in zip(breaks[:-1],breaks[1:]):
            active=[(a,P) for a,P in points if a>=hi]
            test=[lo,hi]
            root=ell+sum(P for a,P in active)/q if q else -1
            if lo<root<hi:test.append(root)
            mm=max(mm,*[abs(q*(ell-x)**2/2+sum(P*(a-x) for a,P in active)) for x in test])
            vv=max(vv,abs(q*(ell-lo)+sum(P for a,P in active)),abs(q*(ell-hi)+sum(P for a,P in active)))
            cuts=np.linspace(lo,hi,5)
            for a,b in zip(cuts[:-1],cuts[1:]):
                opt=minimize_scalar(lambda x:-abs(displacement(x)),bounds=(a,b),method='bounded',options={'xatol':1e-13})
                dd=max(dd,abs(displacement(a)),abs(displacement(b)),-opt.fun)
        values.append((mm,vv,dd))
    return np.array([*np.max(values,axis=0),0.,0.])


def quantities(config):
    s, d = config['shared'], config['chassis']
    pw, lf = config['assumed_partner_values']['powertrain'], config['assumed_partner_values']['lifter']
    w, h, t, L, B = (d[k] for k in ['tube_width_m', 'tube_height_m', 'wall_thickness_m', 'wheelbase_m', 'track_width_m'])
    A = w*h-(w-2*t)*(h-2*t)
    Is = (w*h**3-(w-2*t)*(h-2*t)**3)/12
    Iw = (h*w**3-(h-2*t)*(w-2*t)**3)/12
    extension = max(0., .1-h)
    Hs = d['caster_tube_height_m']+extension
    cg = s['ground_clearance_m']+extension
    top, zref = cg+h, cg+h/2
    extra = 4*d['density_kg_m3']*A*extension
    tube = d['density_kg_m3']*A*(2*L+4*B)
    za = s['ground_clearance_m']+extension/2
    frame_z = (tube+d['bracket_mass_kg'])*zref+extra*za
    mf = tube+d['bracket_mass_kg']+extra
    mb, mo, ml = pw['battery_mass_kg'], pw['equipment_mass_kg'], lf['structural_mass_kg']
    mp, mu, zp, zu = s['payload_mass_kg'], s['wheel_mass_kg'], s['payload_cg_height_m'], s['wheel_cg_height_m']
    zb, zo, zl = d['battery_cg_height_m']+top-.220, d['equipment_cg_height_m']+top-.220, top+lf['raised_height_m']/2
    span = sqrt(lf['arm_length_m']**2-(lf['raised_height_m']-lf['arm_depth_m']-lf['plate_thickness_m'])**2)
    mu_f = d.get('drive_friction_coefficient', 0.)
    Nd = (mf+mp+mb+mo+ml+mu)*sqrt(pw['braking_accel_m_s2']**2+pw['turning_accel_m_s2']**2)/(2*mu_f) if mu_f else 0.
    return locals()


def rebuild_case(config, ex, ey, ax, ay, vertical_multiplier=1.):
    """Build member loads by superposition of static forces and inertia couples."""
    p = quantities(config)
    s, d = p['s'], p['d']
    L, B, S, zr, A = p['L'], p['B'], p['span'], p['zref'], p['A']
    mp, ml, mb, mo, mu = (p[k] for k in ['mp', 'ml', 'mb', 'mo', 'mu'])
    g = s['gravity_m_s2']*vertical_multiplier; mass_per_length = d['density_kg_m3']*A
    allowance = d['bracket_mass_kg']+p['extra']
    mount = [(L-S)/2, (L+S)/2]
    barx = [0., L/3, 2*L/3, L]
    # Closed-form four-corner result: centred masses plus the eccentric payload.
    centered_mass = p['mf']+ml+mb+mo
    centered_mz = p['frame_z']+ml*p['zl']+mb*p['zb']+mo*p['zo']+mu*p['zu']
    corners, lateral = {}, {}
    for end, i in enumerate([-1, 1]):
        for side, j in enumerate([-1, 1]):
            fx, fy = .5+i*ex/L, .5+j*ey/B
            corners[end, side] = centered_mass*g/4+mp*g*fx*fy-i*ax/L*(mp*p['zp']*fy+centered_mz/2)-j*ay/B*(mp*p['zp']*fx+centered_mz/2)
            # Relocating the lower roll-transfer couple from the ends to
            # midspan changes only its fore/aft distribution for eccentric ex.
            corners[end, side] += i*j*ay*mp*zr*ex/(B*L)
            corners[end, side] -= p['Nd']/2
            lateral[end, side] = 0.
    records, bars = [], []
    equipment_moment = mb*(p['zb']-zr)+mo*(p['zo']-zr)
    for k, xx in enumerate(barx):
        component = (mb+mo)/2 if k in [1, 2] else 0.
        point = component*g
        if k in [1, 2]:
            point += (1 if k == 1 else -1)*ax*equipment_moment/(L/3)
        vertical = [(B/2, point)] if component else []
        couples = [(B/2, ay*equipment_moment/2)] if component else []
        rb = (mass_per_length*g*B*B/2+sum(a*P for a, P in vertical)-sum(C for a, C in couples))/B
        ra = mass_per_length*g*B+sum(P for a, P in vertical)-rb
        bar = dict(Member=['Rear crossbar', 'Middle crossbar 1', 'Middle crossbar 2', 'Front crossbar'][k],
                   span=B, loads=vertical, couples=couples, q=mass_per_length*g,
                   horizontal_loads=[(B/2, component*ax)] if component else [], horizontal_q=mass_per_length*ax,
                   axial=abs(ay)*(component+mass_per_length*B)/2, reactions=[ra, rb])
        bars.append(bar)
    drive = []
    for side, j in enumerate([-1, 1]):
        loads, inertial_x, inertial_y = [], [], []
        for i, xx in zip([-1, 1], mount):
            fy, fx = .5+j*ey/B, .5+i*ex/S
            point = mp*g*fx*fy+ml*g/4
            point -= i*ax/S*(mp*(p['zp']-zr)*fy+ml*(p['zl']-zr)/2)
            point -= j*ay/B*(mp*(p['zp']-zr)*fx+ml*(p['zl']-zr)/2)
            loads.append((xx, point))
            inertial_x.append((xx, (mp*fx*fy+ml/4)*ax))
            inertial_y.append((xx, (mp*fx*fy+ml/4)*ay))
        loads += [(xx, bars[k]['reactions'][side]) for k, xx in enumerate(barx)]
        loads += [(0., allowance*g/4), (L, allowance*g/4)]
        roll=ay*((centered_mass+mp)*zr+p['extra']*(p['za']-zr)+mu*p['zu'])
        loads += [(L/2,-j*roll/B)]
        loads += [(L/2,-p['Nd'])]
        for k, xx in enumerate(barx):
            component = (mb+mo)/2 if k in [1, 2] else 0.
            inertial_x.append((xx, (component+mass_per_length*B)*ax/2))
            inertial_y.append((xx, (component+mass_per_length*B)*ay/2))
        inertial_x += [(0., allowance*ax/4), (L, allowance*ax/4)]
        inertial_y += [(0., allowance*ay/4), (L, allowance*ay/4)]
        force = ax*(mp*(.5+j*ey/B)+(centered_mass)/2)
        drive.append(force)
        couples = []
        axial = 0.
        if ax:
            couples = [(L/2, force*zr+mu/2*ax*p['zu']),
                       (0., p['extra']/4*ax*(p['za']-zr)), (L, p['extra']/4*ax*(p['za']-zr))]
            forces = inertial_x+[(L/2, -force)]
            for xx in sorted({0., L, *[a for a, P in forces]}):
                for include in [False, True]:
                    n = mass_per_length*ax*xx+sum(P for a, P in forces if (a <= xx if include else a < xx))
                    axial = max(axial, abs(n))
        records.append(dict(Member=['Left rail', 'Right rail'][side], span=L, loads=loads, couples=couples,
                            q=mass_per_length*g, horizontal_loads=inertial_y if ay else [], horizontal_q=mass_per_length*ay, axial=axial,horizontal_support='middle'))
    return records+bars, corners, lateral, sum(drive)


def build_evidence(model, config):
    """Recompute all 90 cases independently from the configuration."""
    result = model.calculate(config['shared'], config['chassis'], config['assumed_partner_values'])
    p = quantities(config); d = p['d']; E, A, Is, Iw = d['young_modulus_Pa'], p['A'], p['Is'], p['Iw']
    w, h, t = p['w'], p['h'], p['t']
    Qs = (w*h*h-(w-2*t)*(h-2*t)**2)/8
    Qw = (h*w*w-(h-2*t)*(w-2*t)**2)/8
    expected_members, expected_supports, loads_rows, equilibrium = [], [], [], []
    actual_members = result['tables']['members'].set_index(['Case', 'Member'])
    actual_supports = result['tables']['supports'].set_index(['Case', 'End', 'Side'])
    stress_errors = []; displacement_errors = []; force_errors = []
    ms = p['mf']+p['mp']+p['ml']+p['mb']+p['mo']
    for case in result['tables']['cases'].to_dict('records'):
        cid, ax, ay = case['Case'], case['ax'], case['ay']
        ex, ey = case['ex [mm]']/1000, case['ey [mm]']/1000
        kz=case['Vertical multiplier']
        records, corners, lateral, drive_force = rebuild_case(config, ex, ey, ax, ay, kz)
        independent_case = []
        for record in records:
            strong, _, _ = independent_beam(record['span'], record['loads'], record['q'], E, Is, record['couples'])
            if record.get('horizontal_support')=='middle':
                weak=independent_center_supported_beam(record['span'],record['horizontal_loads'],record['horizontal_q'],E,Iw)
            else:
                weak, _, _ = independent_beam(record['span'], record['horizontal_loads'], record['horizontal_q'], E, Iw)
            normal = strong[0]*h/(2*Is)+weak[0]*w/(2*Iw)+record['axial']/A
            stress = sqrt(normal**2+3*((strong[1]*Qs/(2*t*Is))**2+(weak[1]*Qw/(2*t*Iw))**2))
            actual = actual_members.loc[(cid, record['Member'])]
            np.testing.assert_allclose(strong, actual[['M', 'V', 'Deflection', 'RA', 'RB']].to_numpy(dtype=float), rtol=2e-9, atol=1e-9)
            np.testing.assert_allclose(weak[:3], actual[['Weak moment', 'Weak shear', 'Lateral deflection']].to_numpy(dtype=float), rtol=2e-9, atol=1e-9)
            np.testing.assert_allclose(record['axial'], actual['Axial force'], rtol=1e-10, atol=1e-9)
            np.testing.assert_allclose(stress, actual['Stress bound'], rtol=2e-9, atol=1e-5)
            stress_errors.append(abs(stress-actual['Stress bound'])/1e6)
            displacement_errors.append(abs(strong[2]-actual['Deflection'])*1000)
            expected_members.append({'Case': cid, 'Operation': case['Operation'], 'Member': record['Member'],
                'Independent stress [MPa]': stress/1e6, 'Model stress [MPa]': actual['Stress bound']/1e6,
                'Independent sag [mm]': strong[2]*1000, 'Model sag [mm]': actual['Deflection']*1000,
                'Independent weak moment [Nm]': weak[0], 'Axial force [N]': record['axial']})
            independent_case.append((strong[2], stress))
            for kind, entries in [('Vertical point force', record['loads']), ('Vertical-plane couple', record['couples']), ('Horizontal point force', record['horizontal_loads'])]:
                for at, value in entries:
                    loads_rows.append([cid, case['Operation'], record['Member'], kind, at*1000, value])
        shorten = []
        slenderness = 2*p['Hs']/sqrt(min(Is, Iw)/A)
        Sy = d['effective_yield_Pa']
        critical = A*(Sy-Sy*Sy*slenderness*slenderness/(4*pi*pi*E)) if slenderness < sqrt(2*pi*pi*E/Sy) else pi*pi*E*A/slenderness**2
        for (end, side), R in corners.items():
            H = lateral[end, side]
            M = 0.
            stress = sqrt((abs(R)/A+abs(M)*w/(2*Iw))**2+3*(H*Qw/(2*t*Iw))**2)
            buckling = d['strength_factor']*max(R, 0.)/critical
            delta = max(R, 0.)*p['Hs']/(E*A)
            actual = actual_supports.loc[(cid, end, side)]
            expected = [R, H, M, stress/1e6, buckling, delta*1000]
            columns = ['Vertical [N]', 'Lateral [N]', 'Bending moment [Nm]', 'Combined stress [MPa]', 'Buckling utilization', 'Shortening [mm]']
            np.testing.assert_allclose(expected, actual[columns].to_numpy(dtype=float), rtol=1e-10, atol=1e-9)
            force_errors.append(abs(R-actual['Vertical [N]']))
            shorten.append(delta)
            expected_supports.append({'Case': cid, 'Operation': case['Operation'], 'End': end, 'Side': side,
                'Hand vertical [N]': R, 'Model vertical [N]': actual['Vertical [N]'], 'Hand lateral [N]': H,
                'Hand support stress [MPa]': stress/1e6, 'Buckling utilization': buckling})
        sag = max(v[0] for v in independent_case[:2])+max(v[0] for v in independent_case[2:])+max(shorten)
        np.testing.assert_allclose(sag*1000, case['Deflection bound [mm]'], rtol=2e-9, atol=1e-10)
        np.testing.assert_allclose(max(v[1] for v in independent_case)/1e6, case['Stress bound [MPa]'], rtol=2e-9)
        np.testing.assert_allclose(drive_force, ms*ax, atol=1e-9)
        np.testing.assert_allclose(sum(lateral.values()), 0., atol=1e-9)
        mid_reaction=sum(sum(P for _,P in r['horizontal_loads'])+r['horizontal_q']*r['span'] for r in records[:2])
        np.testing.assert_allclose(mid_reaction,ms*ay,atol=1e-9)
        np.testing.assert_allclose(sum(corners.values()), ms*p['s']['gravity_m_s2']*kz-2*p['Nd'], atol=1e-9)
        equilibrium.append([cid, case['Operation'], ex*1000, ey*1000, drive_force, ms*ax,
                            mid_reaction, ms*ay, kz, max(corners.values()), sag*1000])
    tables = {
        'independent_members': pd.DataFrame(expected_members),
        'independent_supports': pd.DataFrame(expected_supports),
        'rebuilt_member_loads': pd.DataFrame(loads_rows, columns=['Case', 'Operation', 'Member', 'Type', 'Position [mm]', 'Force [N] or couple [Nm]']),
        'force_balance': pd.DataFrame(equilibrium, columns=['Case', 'Operation', 'ex [mm]', 'ey [mm]', 'Longitudinal reaction [N]', 'Sprung max [N]', 'Lateral reaction [N]', 'Sprung may [N]', 'Vertical multiplier', 'Maximum corner [N]', 'Independent sag [mm]']),
    }
    summary = {'operating_cases': len(result['tables']['cases']), 'independently_rebuilt_member_cases': len(expected_members),
               'independent_corner_checks': len(expected_supports), 'all_checks_passed': True,
               'maximum_frame_stress_difference_MPa': max(stress_errors),
               'maximum_vertical_sag_difference_mm': max(displacement_errors),
               'maximum_corner_reaction_difference_N': max(force_errors),
               'method': 'Independent load superposition, closed-form corner reactions, cantilever/Green-function displacement and separately evaluated stresses.',
               'scope': 'Checks the specified idealized force paths, not actual wheel contact, traction, joints or fatigue.'}
    return result, tables, summary


# === TABLES, FIGURES AND FILE OUTPUT ===
def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def requirement_table(result):
    table = result['tables']['requirements'].copy()
    table.insert(0, 'Constraint', [f'g{i}' for i in range(1, 14)])
    normalized = result['residuals'][1:] / response_scales()
    table['Normalized residual'] = normalized
    table['Numerical status'] = np.where(normalized <= FEASIBILITY_TOL, 'Pass', 'Fail')
    return table


def plot_operating(result):
    families=['Static','Braking','Turning','Combined','Impact']
    env=result['tables']['cases'].groupby('Family').max(numeric_only=True).reindex(families)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    colors=['#245B87','#D58224','#16877D','#7B4AB0','#C34F5A']
    for ax,key,limit,unit in zip(axes,['Stress bound [MPa]','Deflection bound [mm]'],
                               [100/1.5,2.],['MPa','mm']):
        values=env[key]
        ax.bar(families,values,color=colors)
        if unit=='MPa': ax.axhline(limit,color='#555555',ls='--',label='Strength limit: all cases')
        else: ax.plot([-.5,3.5],[limit,limit],color='#555555',ls='--',label='2 mm: normal operation only')
        for i,value in enumerate(values): ax.text(i,value+.02*max(values),f'{value:.3f}',ha='center',fontsize=9)
        ax.set_ylim(0,1.25*max(limit,values.max()));ax.set_ylabel(unit)
        ax.set_title('Total frame stress' if unit=='MPa' else 'Vertical sag (impact reported separately)')
        ax.tick_params(axis='x',labelrotation=20);ax.legend(fontsize=8);ax.grid(axis='y',alpha=.15)
    return fig


def plot_convergence(history):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
    for run, group in history.groupby('run', sort=False):
        axes[0].plot(group.iteration, group.mass_kg, marker='.', label=run)
        axes[1].semilogy(group.iteration, np.maximum(group.max_violation, 1e-12), marker='.', label=run)
    axes[0].set_ylabel('Chassis mass [kg]')
    axes[1].set_ylabel('Maximum normalized violation')
    axes[1].axhline(FEASIBILITY_TOL, color='black', linestyle='--', label='Acceptance tolerance')
    for ax, title in zip(axes, ['Objective history', 'Constraint feasibility']):
        ax.set_xlabel('Recorded iteration')
        ax.set_title(title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    return fig


def plot_saved_study(table):
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    params = ['payload_kg', 'deflection_limit_mm', 'minimum_length_mm', 'minimum_thickness_mm']
    labels = ['Payload [kg]', 'Deflection limit [mm]', 'Minimum length [mm]', 'Minimum thickness [mm]']
    lhs = table.loc[table.kind.eq('lhs') & table.accepted.eq(True)]
    corners = table.loc[table.kind.eq('corner') & table.accepted.eq(True)]
    reference = table.loc[table.kind.eq('reference') & table.accepted.eq(True)]
    norm = Normalize(table.h.min(), table.h.max())
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout='constrained', sharey=True)
    for ax, key, label in zip(axes.flat, params, labels):
        dots = ax.scatter(lhs[key], lhs.frame_mass_kg, c=lhs.h, cmap='viridis', norm=norm, s=20, alpha=.9)
        ax.scatter(corners[key], corners.frame_mass_kg, s=50, facecolors='none', edgecolors='#E69F00', linewidths=1.2)
        ax.scatter(reference[key], reference.frame_mass_kg, marker='*', s=110, color='#24364A', zorder=5)
        ax.set_xlabel(label)
        ax.set_ylabel('Reoptimized mass [kg]')
        ax.grid(alpha=.2)
    fig.colorbar(dots, ax=axes, label='Optimized tube height h (mm)', shrink=.85, pad=.025)
    fig.legend(handles=[Line2D([],[],marker='o',ls='',color='#16877D',label='200 LHS cases (color = height)'),
                        Line2D([],[],marker='o',ls='',color='#E69F00',markerfacecolor='none',label='16 endpoint cases'),
                        Line2D([],[],marker='*',ls='',color='#24364A',label='Reference')],
               loc='outside upper center',ncol=3,frameon=False,fontsize=10)
    return fig


def save_calculation(result, directory):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in result['tables'].items():
        table.to_csv(out / (name + '.csv'), index=False)
    requirement_table(result).to_csv(out / 'requirements_with_tolerance.csv', index=False)
    write_json(out / 'metrics.json', result['metrics'])


def save_optimization(x, runs, history, directory):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    result = evaluate_design(x)
    save_calculation(result, out / 'solution')
    runs.to_csv(out / 'multistart_runs.csv', index=False)
    history.to_csv(out / 'iteration_history.csv', index=False)
    constraint_activity(x).to_csv(out / 'constraint_activity.csv', index=False)
    comparison_table(result).to_csv(out / 'baseline_comparison.csv', index=False)
    write_json(out / 'solution_summary.json', {
        'model_revision': MODEL_REVISION, 'fresh_optimization': True, 'algorithm': 'SLSQP',
        'solver_options': SOLVER_OPTIONS, 'solution_mm': np.asarray(x).tolist(),
        'metrics': result['metrics'], 'accepted_starts': int(runs.accepted.sum()),
        'maximum_normalized_violation': float(runs.max_violation.max())})
    for name, figure in [('convergence', plot_convergence(history)), ('operating_envelopes', plot_operating(result))]:
        figure.savefig(out / (name + '.png'), dpi=160, bbox_inches='tight')
        plt.close(figure)


def main():
    import argparse
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--starts', type=int, default=6, choices=range(1, 7), help='Number of fresh starting points (default: 6).')
    parser.add_argument('--output', type=Path, default=here / 'results/optimization_script', help='Destination for fresh outputs.')
    parser.add_argument('--verify', action='store_true', help='Also independently verify the fresh optimum.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true', help='Evaluate and independently verify the saved reference; no design solve.')
    mode.add_argument('--sensitivity', action='store_true', help='Reoptimize the complete stored 217-scenario plan.')
    mode.add_argument('--compare-optimizers', action='store_true', help='Compare SLSQP and trust-constr on the same starts and constraints.')
    parser.add_argument('--plan', type=Path, default=here / 'data/sample_plan.csv', help='Sampling CSV for --sensitivity.')
    args = parser.parse_args()
    if args.compare_optimizers:
        _, _, table=compare_optimizers(args.output/'optimizer_comparison',STARTS[:args.starts])
        print(table.to_string(index=False))
        return
    if args.sensitivity:
        table = run_parameter_study(args.plan, args.output / 'sensitivity')
        print(f'Accepted scenarios: {int(table.accepted.sum())}/{len(table)}')
        if not table.accepted.all():
            raise RuntimeError('Some scenarios need review; see saved scenario results.')
        return
    if args.check_only:
        x = REFERENCE_DESIGN_MM.copy()
        result = evaluate_design(x)
        save_calculation(result, args.output / 'saved_reference')
        print('Recalculated stored reference (no optimization):', x)
        print(comparison_table(result).to_string(index=False))
    else:
        x, runs, history = solve_optimization(STARTS[:args.starts])
        save_optimization(x, runs, history, args.output)
        print('\nFresh optimum [w,h,t,L,B] mm:', x)
        print(comparison_table(evaluate_design(x)).to_string(index=False))
        print('\n' + constraint_activity(x).to_string(index=False))
    if args.verify or args.check_only:
        _, tables, summary = build_evidence(SimpleNamespace(calculate=calculate), config_for(x))
        write_json(args.output / 'independent_verification.json', summary)
        for name, table in tables.items():
            table.to_csv(args.output / ('verification_' + name + '.csv'), index=False)
        print('\nIndependent verification:', summary['all_checks_passed'])
    print('\nSaved to', args.output.resolve())


if __name__ == '__main__':
    main()
