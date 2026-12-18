---
name: mlip-d3
description: Add a DFT-D3 dispersion correction to a machine-learned interatomic potential (DeePMD/DPA or MACE) in LAMMPS with pair_style hybrid/overlay. Use when a foundation model trained on PBE or r2SCAN data lacks long-range dispersion and gives too large a volume or too small a bulk modulus for molecular, van der Waals-bonded or hybrid organic-inorganic crystals. Includes a self-test against tad-dftd3.
allowed-tools: Bash, Read
---

# mlip-d3: DFT-D3 dispersion on top of an MLIP

## When to use
Foundation MLIPs trained on PBE (GGA) or r2SCAN data do not contain long-range dispersion. For crystals held together by van der Waals forces they tend to overestimate the equilibrium volume V0 and underestimate the bulk modulus B0. This skill adds Grimme's DFT-D3 correction on top of the MLIP in LAMMPS.

## What has been checked
- PBE-D3(BJ) energies from LAMMPS agree with tad-dftd3 to 0.011%.
- r2SCAN-D3(BJ) energies agree with tad-dftd3 to 0.0001% (r2SCAN parameters added to LAMMPS, see below).
- The overlay is exactly additive: E(hybrid/overlay) differs from E(MLIP) + E(D3) by 4e-8 eV.
- The production path runs on a 268-atom periodic hybrid organic-inorganic crystal with a DPA4 model plus r2SCAN-D3 and plus PBE-D3.
- `mlip_d3.py selftest` repeats the two correctness checks with no external data and should print `SELFTEST: ALL PASS`.
- Before LAMMPS starts, `sp`, `min` and `eos` check that the model and data files exist and that `--elements` gives one element per atom type; when LAMMPS stops, its ERROR lines are printed first.

## Requirements
- LAMMPS with the EXTRA-PAIR package (`pair_style dispersion/d3`) and an MLIP interface:
  - DeePMD/DPA: LAMMPS rebuilt with `-D PKG_EXTRA-PAIR=yes`; the DeePMD plugin `libdeepmd_lmpplugin.so` is loaded at run time.
  - MACE: a LAMMPS build with ML-MACE and EXTRA-PAIR. Convert models first: `mace_create_lammps_model X.model` gives `X.model-lammps.pt`.
- For `--functional r2scan`, the r2SCAN patch below (stock LAMMPS does not include r2SCAN).
- For the self-test: LAMMPS with `pair_style dispersion/d3` only (no MLIP plugin; check [2] also needs the r2SCAN patch), and Python with PyTorch and `tad-dftd3` (0.6.0 tested). `numpy` and `scipy` for the EOS fit.

## Configuration
The script reads its paths from environment variables:

| Variable | Meaning |
|---|---|
| `MLIP_D3_LMP` | LAMMPS binary with `dispersion/d3` (and able to load the DeePMD plugin for `--backend deepmd`) |
| `MLIP_D3_LMP_MACE` | LAMMPS binary with ML-MACE and `dispersion/d3` (only for `--backend mace`) |
| `MLIP_D3_PYENV` | prefix of the Python environment that holds deepmd and torch; used to find the plugin and its libraries (not needed for the self-test) |
| `MLIP_D3_PLUGIN` | optional explicit path to `libdeepmd_lmpplugin.so` |

## Match the D3 flavour to the functional the model was trained on

| Model (examples) | Training data functional | Option |
|---|---|---|
| DPA4 trained on MatPES | r2SCAN | `--functional r2scan` |
| MACE-MPA-0 (MPtrj + Alexandria) | PBE | `--functional pbe` |
| DPA4 trained on OMat24 | PBE | `--functional pbe` |

A ZBL short-range repulsion term does not change this choice: it acts at short range, D3 at long range.

## Usage
```bash
python mlip_d3.py selftest

# single-point energy, D3 on
python mlip_d3.py sp  --model DPA4.pt2 --data s.data --elements "C N H O" --backend deepmd --functional r2scan
python mlip_d3.py sp  --model MACE.model-lammps.pt --data s.data --elements "C N H O" --backend mace --functional pbe
python mlip_d3.py sp  ... --no-d3        # bare MLIP for comparison

# relaxation (box/relax iso)
python mlip_d3.py min --model M.pt2 --data s.data --elements "C N H O"

# equation of state and B0 (isotropic scaling, third-order Birch-Murnaghan fit)
python mlip_d3.py eos --model M.pt2 --data s.data --elements "C N H O" --vrange 0.94 1.06 --npts 9
```
- `--elements` must follow the atom-type order of the data file.
- `--functional`: pbe (default), pbesol, revpbe, tpss, pbe0, and others supported by LAMMPS; r2scan after the patch.
- `--damping`: bj (Becke-Johnson, default) or zero.

## Three pitfalls (the tool handles them; remember them when writing inputs by hand)
1. `atom_modify map yes`: local models such as DPA4 need it for ghost-atom folding; without it LAMMPS stops with MPI_Abort.
2. `comm_modify cutoff` of about 2.3 x rthr: the D3 cutoff is often larger than the cell, and without a larger ghost region LAMMPS fails in neighbor binning. The tool sets it from rthr.
3. D3 cutoff rthr: 15 Angstrom by default for small periodic cells (the r^-6 tail is essentially converged); up to 50 Angstrom for molecular clusters.

## Models that already include dispersion: do not add D3
MACE-OFF23/24 were trained on wB97M-D3(BJ) data, so dispersion is learned. Use `pair_style mace no_domain_decomposition` and `pair_coeff * * MACE-OFF23_medium.model-lammps.pt <elements>` directly. MACE-OFF covers H, C, N, O, F, P, S, Cl, Br and I only, so it cannot describe a whole crystal that contains a transition metal; whether a cut-out cluster is good enough is a scientific judgement. MACE-OFF is under the Academic Software License.

## Adding r2SCAN-D3 to LAMMPS
In `src/EXTRA-PAIR/pair_dispersion_d3.cpp`, add `{"r2scan", 53}` to the BJ functional table and a matching `case 53` with s6 = 1.0, s8 = 0.78981345, a1 = 0.49484001, a2 = 5.73083694 (simple-dftd3 parameters.toml; DOI 10.1063/5.0041008). Keep a copy of the original file. Self-test check [2] confirms the patch.

## Limits
- On a 32 GB GPU, a 2,144-atom DPA4 cell used 22.5 GB: run one job per GPU at a time.
- Functional names are checked by LAMMPS: an unsupported name stops it with `Functional ... not supported with bj damping function`, which the tool prints.
- An ASE path with simple-dftd3 is useful only for static cross-checks of EOS or frequencies; production MD should run in LAMMPS.
