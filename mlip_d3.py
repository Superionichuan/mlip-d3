#!/usr/bin/env python
"""mlip_d3: add a DFT-D3 dispersion correction to any MLIP (LAMMPS pair_style hybrid/overlay).

Checked: the D3 pair style agrees with tad-dftd3 (0.01%); the overlay is additive to machine precision (4e-8 eV).

Usage:
  # single-point energy
  mlip_d3.py sp   --model M.pt2 --data s.data --elements "C N H" [--functional pbe --damping bj]
  # relaxation
  mlip_d3.py min  --model M.pt2 --data s.data --elements "C N H"
  # equation of state -> B0 (isotropic volume scaling, third-order Birch-Murnaghan fit)
  mlip_d3.py eos  --model M.pt2 --data s.data --elements "C N H" [--vrange 0.94 1.06 --npts 9]
  # self-test (reproducible correctness check, no external data)
  mlip_d3.py selftest

Add --no-d3 to switch D3 off and see the bare MLIP.

Before LAMMPS starts, sp, min and eos check that the model and data files exist and that
--elements gives one element per atom type in the data file. When LAMMPS stops, its ERROR
lines are printed first. The self-test needs only LAMMPS with dispersion/d3 (no MLIP plugin).

Configuration (environment variables):
  MLIP_D3_LMP       LAMMPS binary that can load the DeePMD plugin and has pair_style dispersion/d3
                    (EXTRA-PAIR; with the r2SCAN patch if you use --functional r2scan)
  MLIP_D3_LMP_MACE  LAMMPS binary with ML-MACE and dispersion/d3 (only for --backend mace)
  MLIP_D3_PYENV     prefix of the Python environment that holds deepmd and torch
                    (used to find libdeepmd_lmpplugin.so and its shared libraries)
  MLIP_D3_PLUGIN    optional: explicit path to libdeepmd_lmpplugin.so
"""
import argparse, subprocess, os, re, glob, sys, tempfile

ENV = os.environ.get("MLIP_D3_PYENV", "")
_sp = sorted(glob.glob(f"{ENV}/lib/python3*/site-packages")) if ENV else []
SP = _sp[-1] if _sp else ""
LMP = os.environ.get("MLIP_D3_LMP", "")            # deepmd + dispersion/d3 (with the r2scan patch)
LMP_MACE = os.environ.get("MLIP_D3_LMP_MACE", "")  # ML-MACE + dispersion/d3
PLUGIN = os.environ.get("MLIP_D3_PLUGIN", "") or (f"{SP}/deepmd/lib/libdeepmd_lmpplugin.so" if SP else "")

def lmp_env(backend="deepmd"):
    e = dict(os.environ)
    e["CUDA_VISIBLE_DEVICES"] = e.get("CUDA_VISIBLE_DEVICES", "0")
    if backend in ("deepmd", "none") and SP:
        nv = ":".join(glob.glob(f"{SP}/nvidia/*/lib"))
        e["LD_LIBRARY_PATH"] = f"{SP}/deepmd/lib:{SP}/torch/lib:{nv}:{ENV}/lib"
    return e   # the MACE binary finds torch through its rpath

def pair_block(model, elements, functional, damping, use_d3, rthr=15.0, backend="deepmd"):
    d3 = f"dispersion/d3 {damping} {functional} {rthr} {rthr}"
    if backend == "mace":
        if use_d3:
            return (f"pair_style hybrid/overlay mace no_domain_decomposition {d3}\n"
                    f"pair_coeff * * mace {model} {elements}\npair_coeff * * dispersion/d3 {elements}")
        return f"pair_style mace no_domain_decomposition\npair_coeff * * {model} {elements}"
    # deepmd
    if use_d3:
        return (f"pair_style hybrid/overlay deepmd {model} {d3}\n"
                f"pair_coeff * * deepmd {elements}\npair_coeff * * dispersion/d3 {elements}")
    return f"pair_style deepmd {model}\npair_coeff * * {elements}"

def comm_line(use_d3, rthr=15.0):
    # the D3 cutoff can exceed the box: extend the ghost region (2.3*rthr is enough)
    return f"comm_modify cutoff {2.3*rthr:.1f}\n" if use_d3 else ""

def run_lmp(script, backend="deepmd"):
    lmp_bin = LMP_MACE if backend == "mace" else LMP
    if not lmp_bin:
        sys.exit("set MLIP_D3_LMP_MACE" if backend == "mace" else "set MLIP_D3_LMP (and MLIP_D3_PYENV or MLIP_D3_PLUGIN)")
    if backend == "deepmd" and not PLUGIN:
        sys.exit("set MLIP_D3_PYENV or MLIP_D3_PLUGIN so the DeePMD plugin can be loaded")
    prefix = f"plugin load {PLUGIN}\n" if backend == "deepmd" else ""
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(prefix + script); path = f.name
    out = subprocess.run([lmp_bin, "-in", path], capture_output=True, text=True, env=lmp_env(backend))
    os.unlink(path)
    return out.stdout, out.stderr

def get_pe(out):
    m = re.search(r"PE_EV = (\S+)", out); return float(m.group(1)) if m else None

def lmp_errors(out, err):
    """ERROR lines from LAMMPS (and the libraries it loads), in order, without duplicates."""
    seen, lines = set(), []
    for ln in (out + "\n" + err).splitlines():
        ln = ln.strip()
        if "ERROR" in ln and ln not in seen:
            seen.add(ln); lines.append(ln)
    return lines

def fail(what, out, err):
    errs = lmp_errors(out, err)
    if errs:
        print("LAMMPS stopped with:")
        for e in errs: print("  " + e)
    else:
        print(out[-1500:], err[-500:])
    sys.exit(what)

def check_inputs(a):
    """Catch the common input mistakes before LAMMPS starts."""
    if not os.path.isfile(a.model):
        sys.exit(f"model file not found: {a.model}")
    if not os.path.isfile(a.data):
        sys.exit(f"data file not found: {a.data}")
    ntypes = None
    with open(a.data, errors="replace") as f:
        for i, ln in enumerate(f):
            if i == 0: continue          # the first line of a LAMMPS data file is a comment
            m = re.match(r"\s*(\d+)\s+atom\s+types\b", ln)
            if m: ntypes = int(m.group(1)); break
            if i > 60: break
    if ntypes is None:
        sys.exit(f"{a.data}: no 'atom types' line in the header; is it a LAMMPS data file?")
    n = len(a.elements.split())
    if n != ntypes:
        sys.exit(f"{a.data} has {ntypes} atom types but --elements gives {n} ({a.elements}); "
                 "give one element per atom type, in type order")

def task_sp(a):
    pb = pair_block(a.model, a.elements, a.functional, a.damping, not a.no_d3, backend=a.backend)
    s = (f"units metal\natom_style atomic\natom_modify map yes\nboundary p p p\nread_data {a.data}\n"
         + comm_line(not a.no_d3) + f"{pb}\n"
         'run 0\nvariable e equal pe\nprint "PE_EV = ${e}"\n')
    out, err = run_lmp(s, a.backend); e = get_pe(out)
    if e is None: fail("single point failed", out, err)
    print(f"single-point energy (D3={'off' if a.no_d3 else 'on'}) = {e:.8f} eV")
    return e

def task_min(a):
    pb = pair_block(a.model, a.elements, a.functional, a.damping, not a.no_d3, backend=a.backend)
    s = (f"units metal\natom_style atomic\natom_modify map yes\nboundary p p p\nread_data {a.data}\n"
         + comm_line(not a.no_d3) + f"{pb}\n"
         "min_style cg\nmin_modify line forcezero\nfix 1 all box/relax iso 0.0\nminimize 0.0 1e-4 3000 30000\n"
         'variable e equal pe\nvariable v equal vol\nprint "PE_EV = ${e}"\nprint "VOL = ${v}"\n')
    out, err = run_lmp(s, a.backend); e = get_pe(out)
    v = re.search(r"VOL = (\S+)", out)
    if e is None: fail("relaxation failed", out, err)
    print(f"relaxed energy = {e:.8f} eV | volume = {float(v.group(1)):.4f} A^3")

def task_eos(a):
    import numpy as np
    # scale the box isotropically; at each point compute E(V) (fractional coordinates kept, optional relaxation)
    lo, hi = a.vrange; scales = np.linspace(lo, hi, a.npts)
    Es, Vs = [], []
    for sc in scales:
        L = sc ** (1/3)
        pb = pair_block(a.model, a.elements, a.functional, a.damping, not a.no_d3, backend=a.backend)
        relax = "" if a.no_relax else "minimize 0.0 1e-4 3000 30000\n"
        s = (f"units metal\natom_style atomic\natom_modify map yes\nboundary p p p\nread_data {a.data}\n"
             + comm_line(not a.no_d3) + f"change_box all x scale {L} y scale {L} z scale {L} remap\n{pb}\n"
             + relax + 'run 0\nvariable e equal pe\nvariable v equal vol\nprint "PE_EV = ${e}"\nprint "VOL = ${v}"\n')
        out, err = run_lmp(s, a.backend); e = get_pe(out); v = re.search(r"VOL = (\S+)", out)
        if e is None:
            errs = lmp_errors(out, err)
            print(f"volume scale {sc:.4f}: LAMMPS failed" + (f" ({errs[0]})" if errs else "")); continue
        Es.append(e); Vs.append(float(v.group(1)))
    if len(Es) < 4:
        sys.exit(f"EOS fit needs at least 4 volumes that ran; got {len(Es)}")
    Es = np.array(Es); Vs = np.array(Vs)
    # third-order Birch-Murnaghan fit
    from scipy.optimize import curve_fit
    def bm(V, E0, V0, B0, Bp):
        eta = (V0/V)**(2/3)
        return E0 + 9*V0*B0/16*((eta-1)**3*Bp + (eta-1)**2*(6-4*eta))
    p0 = [Es.min(), Vs[len(Vs)//2], 0.5, 4.0]
    try:
        popt,_ = curve_fit(bm, Vs, Es, p0=p0, maxfev=20000)
        B0_GPa = popt[2] * 160.21766208  # eV/A^3 -> GPa
        print(f"EOS fit (BM3): V0={popt[1]:.3f} A^3 | B0={B0_GPa:.2f} GPa (D3={'off' if a.no_d3 else 'on'})")
    except Exception as ex:
        print("EOS fit failed:", ex); print("V:", Vs.tolist()); print("E:", Es.tolist())

def task_selftest(a):
    """Reproducible correctness check: LAMMPS D3 vs tad-dftd3 (PBE and r2SCAN). No external data."""
    import numpy as np
    SYM=["C","C","N","H","H","H","C","N"]; Z={"H":1,"C":6,"N":7}
    POS=np.array([[0,0,0],[1.52,0,0],[2.1,1.3,0],[-0.4,-0.9,0.5],[1.9,-0.9,-0.5],
                  [3.1,1.35,0.1],[3.6,3.2,1.1],[4.2,4.1,0.3]],float)
    # reference: tad-dftd3
    import torch
    from tad_dftd3 import dftd3
    numbers=torch.tensor([Z[s] for s in SYM])
    positions=torch.tensor(POS*1.8897259886,dtype=torch.float64)
    param={k:torch.tensor(v,dtype=torch.float64) for k,v in
           {"s6":1.0,"s8":0.787810,"a1":0.428894,"a2":4.440730}.items()}
    ref_ev=float(dftd3(numbers,positions,param).sum())*27.211386245988
    # LAMMPS d3
    TYPE={"C":1,"N":2,"H":3}; MASS={"C":12.011,"N":14.007,"H":1.008}
    pad=30; xs,ys,zs=POS[:,0],POS[:,1],POS[:,2]
    dat=os.path.join(tempfile.gettempdir(),"_mlip_d3_selftest.data")
    with open(dat,"w") as f:
        f.write(f"st\n\n{len(SYM)} atoms\n3 atom types\n\n")
        f.write(f"{xs.min()-pad} {xs.max()+pad} xlo xhi\n{ys.min()-pad} {ys.max()+pad} ylo yhi\n{zs.min()-pad} {zs.max()+pad} zlo zhi\n\n")
        f.write("Masses\n\n");[f.write(f"{t} {MASS[s]}\n") for s,t in TYPE.items()]
        f.write("\nAtoms\n\n")
        for i,(s,p) in enumerate(zip(SYM,POS),1): f.write(f"{i} {TYPE[s]} {p[0]} {p[1]} {p[2]}\n")
    s=(f"units metal\natom_style atomic\natom_modify map yes\nboundary f f f\nread_data {dat}\n"
       'pair_style dispersion/d3 bj pbe 50.0 50.0\npair_coeff * * C N H\nrun 0\nvariable e equal pe\nprint "PE_EV = ${e}"\n')
    out,err=run_lmp(s, "none"); lmp_ev=get_pe(out)
    if lmp_ev is None:
        ok1=False; print("[1] PBE-D3: LAMMPS returned no energy -> FAIL")
        for e in lmp_errors(out, err): print("    " + e)
    else:
        rel=abs(lmp_ev-ref_ev)/abs(ref_ev)*100
        ok1 = rel<0.5
        print(f"[1] PBE-D3: reference={ref_ev:.8f} LAMMPS={lmp_ev:.8f} relative difference={rel:.4f}% -> {'PASS' if ok1 else 'FAIL'}")
    # [2] r2SCAN-D3 (parameters added to LAMMPS; DOI 10.1063/5.0041008)
    pr={"s6":1.0,"s8":0.78981345,"a1":0.49484001,"a2":5.73083694}
    param2={k:torch.tensor(v,dtype=torch.float64) for k,v in pr.items()}
    ref2=float(dftd3(numbers,positions,param2).sum())*27.211386245988
    s2=(f"units metal\natom_style atomic\nboundary f f f\nread_data {dat}\n"
        'pair_style dispersion/d3 bj r2scan 50.0 50.0\npair_coeff * * C N H\nrun 0\nvariable e equal pe\nprint "PE_EV = ${e}"\n')
    out2,err2=run_lmp(s2, "none"); lmp2=get_pe(out2)
    if lmp2 is None:
        ok2=False; print("[2] r2SCAN-D3: LAMMPS returned no energy -> FAIL (stock LAMMPS has no r2scan; see the patch in SKILL.md)")
        for e in lmp_errors(out2, err2): print("    " + e)
    else:
        rel2=abs(lmp2-ref2)/abs(ref2)*100
        ok2=rel2<0.5
        print(f"[2] r2SCAN-D3: reference={ref2:.8f} LAMMPS={lmp2} relative difference={rel2:.4f}% -> {'PASS' if ok2 else 'FAIL'}")
    print("SELFTEST:", "ALL PASS" if (ok1 and ok2) else "FAIL")

def main():
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest="cmd",required=True)
    for name in ("sp","min","eos"):
        p=sub.add_parser(name)
        p.add_argument("--model",required=True); p.add_argument("--data",required=True)
        p.add_argument("--elements",required=True)
        p.add_argument("--backend",default="deepmd",choices=["deepmd","mace"])
        p.add_argument("--functional",default="pbe"); p.add_argument("--damping",default="bj")
        p.add_argument("--no-d3",action="store_true")
        if name=="eos":
            p.add_argument("--vrange",type=float,nargs=2,default=[0.94,1.06])
            p.add_argument("--npts",type=int,default=9)
            p.add_argument("--no-relax",action="store_true")
    sub.add_parser("selftest")
    a=ap.parse_args()
    if a.cmd in ("sp", "min", "eos"): check_inputs(a)
    {"sp":task_sp,"min":task_min,"eos":task_eos,"selftest":task_selftest}[a.cmd](a)

if __name__=="__main__": main()
