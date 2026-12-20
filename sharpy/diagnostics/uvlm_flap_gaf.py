"""Generalised aerodynamic forces of each flap band from the uncoupled linear UVLM.

Diagnostic for Supplemental Section S3 (flap phase). Requires SHARPy. Builds the AEGIS
layout case with ``uvlm_aegis_layout.assemble`` and evaluates the UVLM transfer from the
flap deflection and deflection-rate inputs to the four modal forces at reduced
frequencies k = 0..0.4. Writes ``aero_gaf.npz`` and ``xyz.npy`` in the current directory.

Usage (from a work directory, with SHARPy installed)::

    python <repo>/sharpy/diagnostics/uvlm_flap_gaf.py --workdir cases
"""
import argparse, os, sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import uvlm_aegis_layout as layout
from uvlm_export_plant import parse_variables
_p=argparse.ArgumentParser(); _p.add_argument('--workdir', default='cases'); _cli=_p.parse_args()
class A: pass
args=A(); args.density=1.225; args.chordwise=16; args.spanwise=32; args.wake_factor=10; args.modes=8
args.krylov_order=0; args.krylov_freqs=[0.0]; args.cores=2
args.workdir=_cli.workdir
data,wing,route=layout.assemble(args)
ls=data.linear.linear_system
uv=ls.uvlm.ss
print('uvlm ss', uv.A.shape, uv.B.shape, uv.C.shape, flush=True)
iv=parse_variables(uv.input_variables); ov=parse_variables(uv.output_variables)
print(iv, ov, 'dt', uv.dt, flush=True)
A_=sp.csc_matrix(uv.A); B=sp.csc_matrix(uv.B).toarray(); C=sp.csr_matrix(uv.C); D=sp.csr_matrix(uv.D).toarray()
inn=list(range(*iv['q']))+list(range(*iv['q_dot']))+list(range(*iv['control_surface_deflection']))+list(range(*iv['dot_control_surface_deflection']))
ks=[0.0,0.1,0.2,0.3,0.4]
res=np.zeros((len(ks),C.shape[0],20),complex)
n=A_.shape[0]
for i,k in enumerate(ks):
    z=np.exp(1j*k*uv.dt)
    lu=spl.splu(sp.csc_matrix(z*sp.identity(n)-A_))
    X=lu.solve(B[:,inn].astype(complex))
    res[i]=C@X+D[:,inn]
    print('k',k,flush=True)
np.savez('aero_gaf.npz',ks=ks,G=res,dt=uv.dt,U=np.asarray(ls.beam.sys.U),L=float(ls.uvlm.sys.ScalingFacts['length']),
 ScalF={k:float(v) for k,v in ls.uvlm.sys.ScalingFacts.items()}, out_names=str(ov), in_names=str(iv))
import h5py, glob
fem=sorted(glob.glob(route+'/*.fem.h5'))[0]
with h5py.File(fem,'r') as h: xyz=np.asarray(h['coordinates'][:])
np.save('xyz.npy',xyz)
print('done')
