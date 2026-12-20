"""Compare the UVLM flap forces (from uvlm_flap_gaf.py) with the AEGIS strip-theory flap model.

Fits effective complex flap lift and moment coefficients per band to the UVLM generalised
forces and prints them next to the AEGIS thin-airfoil values. Run from the work directory
that holds ``aero_gaf.npz`` and ``xyz.npy``, with the repository on PYTHONPATH.
"""
import numpy as np, sys
from aegis.physics.aeroelastic import AeroelasticModel, _band_overlap
from aegis.physics.wing import GOLAND_WING
from aegis.physics.thin_airfoil import flap_derivatives
W='./'
f=np.load(W+'aero_gaf.npz',allow_pickle=True); ks=f['ks']; G=f['G']; U=f['U']; L=float(f['L']); xyz=np.load(W+'xyz.npy')
print('U',U.shape,'xyz',xyz.shape,'L',L, 'ScalF',f['ScalF'])
rho=1.225
w=GOLAND_WING; m=AeroelasticModel(w)
nfree=int(np.sum(xyz[1:,1]>0))
grid=np.concatenate([[0],xyz[1:1+nfree,1]])
print('grid',np.round(grid,2))
uz=np.vstack([np.zeros((1,4)),U[[6*k+2 for k in range(nfree)]]]); ry=np.vstack([np.zeros((1,4)),U[[6*k+4 for k in range(nfree)]]])
rx=np.vstack([np.zeros((1,4)),U[[6*k+3 for k in range(nfree)]]])
print('tip uz',uz[-1],'ry',ry[-1],'rx',rx[-1])
yc=m._strip_centers; wd=m._strip_widths
sh=lambda M: np.array([[np.interp(y,grid,M[:,i]) for i in range(4)] for y in yc])
UZ=sh(uz); RY=sh(ry)
U0=1.0
# AEGIS GAF in SHARPy mode basis per unit dyn-pressure*..., per rad: 0.5 rho U^2 * sum ov*( uz c cl_d + s*ry c^2 cm_d )
for tw in (+1,-1):
    pass
def aegis_gaf(k,tw):
    d=flap_derivatives(w.surfaces[k].hinge_frac,w.ea_frac)
    ov=_band_overlap(yc,wd,w.surfaces[k].y_start_frac*w.semispan,w.surfaces[k].y_end_frac*w.semispan)
    return 0.5*rho*(ov[:,None]*(UZ*w.chord*d.cl_delta+tw*RY*w.chord**2*d.cm_delta_elastic_axis)).sum(0), ov.sum()
ofs=[8,9,10]
print('hinge/ea',[s.hinge_frac for s in w.surfaces],w.ea_frac)
for ik,kk in enumerate(ks):
    print('=== k=%.1f'%kk)
    for s in range(3):
        Qd=0.5*rho*L*G[ik,:,8+s]      # per rad, per U^2   (u_d=delta/L)
        Qr=0.5*rho*L**2*G[ik,:,14+s]  # per (rad/s) per U : u_r=delta_dot/U -> 0.5 rho U^2L^2 Q/U ; here /U omitted, U-scaled
        # careful: Q_phys/delta = 0.5 rho U^2 L Q*_d ; Q_phys/delta_dot = 0.5 rho U L^2 Q*_r. Express rate part per (delta*jw) -> *(w/U)... skip
        for tw in (1,):
            a,_=aegis_gaf(s,tw)
            a2,_=aegis_gaf(s,-tw)
            print(f' surf{s} UVLM Q/(U^2) mag', np.round(np.abs(Qd),4),'ph',np.round(np.angle(Qd,deg=True),0))
            print(f'        AEGIS(tw+)      ', np.round(np.abs(a),4),'(tw-)',np.round(np.abs(a2),4), 'sign Re ratio +', np.round(np.real(Qd)/a if kk==0 else np.zeros(4),2))
print('######## signed k=0')
np.set_printoptions(linewidth=200)
for tw in (1,-1):
    err=0; ref=0
    for s in range(3):
        a,_=aegis_gaf(s,tw); q=np.real(0.5*rho*L*G[0,:,8+s])
        err+=np.sum((q-a)**2); ref+=np.sum(q**2)
    print('tw',tw,'rel err',np.sqrt(err/ref))
tw=1
for s in range(3):
    a,_=aegis_gaf(s,tw); q=np.real(0.5*rho*L*G[0,:,8+s])
    print('surf',s,'UVLM',np.round(q,4),'AEGIS',np.round(a,4))
# also: with the code's factor L (u_d=delta): Q = 0.5 rho L^2 G
# decompose: lift part vs moment part
for s in range(3):
    d=flap_derivatives(w.surfaces[s].hinge_frac,w.ea_frac)
    ov=_band_overlap(yc,wd,w.surfaces[s].y_start_frac*w.semispan,w.surfaces[s].y_end_frac*w.semispan)
    lift=0.5*rho*(ov[:,None]*UZ*w.chord*d.cl_delta).sum(0); mom=0.5*rho*(ov[:,None]*RY*w.chord**2*d.cm_delta_elastic_axis).sum(0)
    print('surf',s,'lift part',np.round(lift,4),'moment part',np.round(mom,4),'cl_d',round(d.cl_delta,3),'cm_ea',round(d.cm_delta_elastic_axis,3),'ov',ov.sum())
print('######## effective complex Cl, Cm_EA per surface (UVLM) via LSQ over 4 modes; physical flap, delta_dot=j w delta')
for s in range(3):
    d=flap_derivatives(w.surfaces[s].hinge_frac,w.ea_frac)
    ov=_band_overlap(yc,wd,w.surfaces[s].y_start_frac*w.semispan,w.surfaces[s].y_end_frac*w.semispan)
    Mx=0.5*rho*np.stack([(ov[:,None]*UZ*w.chord).sum(0),(ov[:,None]*RY*w.chord**2).sum(0)],axis=1)  # 4x2
    print(f'surf{s}: AEGIS Cl={d.cl_delta:.2f} Cm_ea={d.cm_delta_elastic_axis:.2f}')
    for ik,kk in enumerate(ks):
        Gt=0.5*rho*L*(G[ik,:,8+s]+1j*kk*G[ik,:,14+s])  # per U^2, per rad (physical convention)
        Gs=0.5*rho*L*(G[ik,:,8+s])
        x,res,_,_=np.linalg.lstsq(Mx.astype(complex),Gt,rcond=None)
        r=np.linalg.norm(Mx@x-Gt)/np.linalg.norm(Gt)
        xs=np.linalg.lstsq(Mx.astype(complex),Gs,rcond=None)[0]
        print(f'   k={kk:.1f} total: Cl={abs(x[0]):.2f}/{np.angle(x[0],deg=True):5.0f}deg  Cm={abs(x[1]):.2f}/{np.angle(x[1],deg=True):5.0f}deg  (fit resid {r:.2f}) | defl-only Cl={xs[0]:.2f} Cm={xs[1]:.2f}')
