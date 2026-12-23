"""Model gate fidelities for indirect-exciton spin qubits (predictions, not measurements).

Assumptions: radiative lifetime 30 ns; isotropic spin depolarisation time tau_s;
instant switching; no dark-state leakage, residual splitting or charge noise.
F_cond counts surviving excitons only; F_uncond counts a lost exciton as failure.
The controlled-Z figures also leave out the spin-selective transfer steps.
Run: python ix_gate_fidelity.py   (needs numpy and scipy)
"""
import numpy as np
from scipy.linalg import expm
hbar=6.582119569e-16  # eV s
h=2*np.pi*hbar
ns=1e-9
# basis: 0 = vacuum, 1 = X+1, 2 = X-1
def op(i,j,n=3):
    m=np.zeros((n,n),complex); m[i,j]=1; return m
sx=op(1,2)+op(2,1); sy=-1j*op(1,2)+1j*op(2,1); sz=op(1,1)-op(2,2)
P=op(1,1)+op(2,2)
def liou(H,Ls):
    I=np.eye(3)
    L=-1j/hbar*(np.kron(H,I)-np.kron(I,H.T))
    for c in Ls:
        cc=c.conj().T@c
        L+=np.kron(c,c.conj())-0.5*(np.kron(cc,I)+np.kron(I,cc.T))
    return L
states=[[1,0],[0,1],[1,1],[1,-1],[1,1j],[1,-1j]]
def fid(delta_ueV,tau_r,tau_s):
    d=delta_ueV*1e-6
    t=np.pi*hbar/d
    H=d/2*sx
    Ls=[np.sqrt(1/(tau_r*ns))*op(0,1),np.sqrt(1/(tau_r*ns))*op(0,2)]
    # isotropic spin depolarisation: Bloch vector decays as exp(-t/tau_s)
    Ls+= [np.sqrt(1/(4*tau_s*ns))*s for s in (sx,sy,sz)]
    E=expm(liou(H,Ls)*t)
    U=np.array([[0,-1j],[-1j,0]])
    Fu=0;S=0
    for s in states:
        v=np.array(s,complex); v/=np.linalg.norm(v)
        psi=np.r_[0,v]
        rho=(E@np.outer(psi,psi.conj()).ravel()).reshape(3,3)
        tgt=np.r_[0,U@v]
        Fu+=np.real(tgt.conj()@rho@tgt); S+=np.real(np.trace(P@rho))
    Fu/=6;S/=6
    return t/ns,S,Fu/S,Fu
print("delta  t_ns  survival  F_cond  F_uncond")
for tau_s in (10,30):
    print("tau_s",tau_s)
    for d in (0.01,0.03,0.1,0.3,1,3,10):
        t,S,Fc,Fu=fid(d,30,tau_s)
        an=(1+np.exp(-t/tau_s))/2
        print(f"{d:6} {t:8.3f} {S:.4f} {Fc:.4f} {Fu:.4f}  analytic {an:.4f}")
# thresholds: delta needed for F_cond >= 0.99
for tau_s in (10,30):
    t=-tau_s*np.log(2*0.99-1); print("tau_s",tau_s,"t99 ns",t,"delta99 ueV",h/(2*t*ns)*1e6)
# control error: rotation-angle error eps
for frac in (0.01,0.05,0.1):
    e=np.pi*frac; print("angle err",frac,(2+np.cos(e))/3)
# two-qubit dipolar CZ
k=1.439964/12.9  # eV nm
d=12.0
for r in (50,100,200):
    U=2*k*(1/r-1/np.sqrt(r*r+d*d))
    t=h/(2*U)/ns
    lam=np.exp(-t/10); Fp=((1+3*lam)/4)**2; Fa=(4*Fp+1)/5; S=np.exp(-2*t/30)
    print("r",r,"dU ueV",U*1e6,"t_ns",t,"F_cond",Fa,"F_unc",Fa*S)
    print("  field noise scale V/cm", (hbar/(t*ns))/(d*1e-7))
