"""Pilot device estimates at 1 V. Inputs are sizing choices, never derived specs."""
import math

KB=1.380649e-23
FS=6e9


def size_value(v):
    if type(v) is not int or not 1<=v<=64:
        raise ValueError('size must be an integer from 1 to 64')
    return v


def primitive(kind,units):
    s=size_value(units)
    # Unit geometry and a fixed current density define one operating point.
    c=2e-15*s
    bias=50e-6*s
    gm=16*bias
    base=dict(area_um2=1.2*s,static_w=0.,energy_j=0.)
    if kind in ('sf','reference','residue_amp'):
        gain=.88 if kind!='residue_amp' else 2.
        # For SF: gmb+gds = 0.13636 gm. For the amplifier: a resistive load.
        base.update(static_w=bias,gain=gain,rout_ohm=gain/gm,cgg_f=c,
                    gm_s=gm,ft_hz=gm/(2*math.pi*c),slew_current_a=bias)
    elif kind=='capacitor':
        base.update(c_f=c,area_um2=c/1e-15,noise_variance_v2=KB*300/c)
    elif kind in ('switch','clock'):
        base.update(ron_ohm=400/s,clock_cap_f=c,drain_cap_f=c/2,energy_j=c)
    elif kind=='comparator':
        base.update(input_cap_f=c,noise_variance_v2=KB*300/c,
                    tau_s=c/gm,energy_j=4*c,static_w=bias)
    elif kind=='logic':
        base.update(energy_j=c)
    else:
        raise ValueError('unknown primitive')
    return base


def inventory(design):
    if set(design)!={'topology','size'}:
        raise ValueError('only topology and common unit sizing are free')
    s=size_value(design['size'])
    if design['topology']=='sf_pipeline_10':
        counts=dict(sf=22,switch=80,capacitor=20,comparator=10,clock=4,reference=2,logic=10)
    elif design['topology']=='flash_7':
        counts=dict(sf=2,switch=2,capacitor=2,comparator=127,clock=2,reference=128,logic=127)
    else:
        raise ValueError('unsupported template')
    parts={k:dict(primitive(k,s),count=n) for k,n in counts.items()}
    return dict(instances=parts,estimated_power_mw=1000*sum(
        p['count']*(p['static_w']+FS*p['energy_j']) for p in parts.values()),
        estimated_area_mm2=1e-6*sum(p['count']*p['area_um2'] for p in parts.values()))


def rc_settling(r,c,relative_error=.01):
    if min(r,c)<=0 or not 0<relative_error<1:
        raise ValueError('invalid RC test')
    return -math.log(relative_error)*r*c


def feedback_voltage(g,f,cs,cp):
    """Inverse for the stated differential switched-cap G,F model only."""
    if not all(math.isfinite(v) for v in (g,f,cs,cp)) or min(g,f,cs)<=0 or cp<0:
        raise ValueError('invalid stage')
    return 2*f/g*(cs+cp)/cs


def residue_weights(gains,feedback):
    import numpy as np
    gains=np.asarray(gains)
    feedback=np.asarray(feedback)
    if gains.shape!=feedback.shape or gains.ndim!=1 or not np.all((gains>1)&(gains<=2)):
        raise ValueError('invalid stage parameters')
    return feedback/np.cumprod(gains)

