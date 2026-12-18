# mlip-d3

A Claude skill that adds Grimme's DFT-D3 dispersion correction to a machine-learned interatomic potential (DeePMD/DPA or MACE) in LAMMPS, using `pair_style hybrid/overlay`.

Foundation MLIPs trained on PBE or r2SCAN data contain no long-range dispersion. For molecular, van der Waals-bonded or hybrid organic-inorganic crystals they tend to give too large a volume and too small a bulk modulus. The skill runs single points, relaxations and equations of state with D3 switched on or off, and it checks itself against tad-dftd3, an independent implementation of D3 in PyTorch.

## Files

- `SKILL.md`: the skill that Claude reads (when to use it, options, pitfalls, limits)
- `mlip_d3.py`: the script (`sp`, `min`, `eos`, `selftest`)

## Requirements

- Linux, Python 3 (tested with 3.12).
- LAMMPS with the EXTRA-PAIR package (`pair_style dispersion/d3`). Tested with LAMMPS stable 22 Jul 2025 (update 2), built with `-D PKG_EXTRA-PAIR=yes`.
- Python packages: `torch`, `tad-dftd3` (0.6.0 tested), `numpy`; `scipy` for `eos`.
- For MLIP runs only: the DeePMD-kit LAMMPS plugin or a LAMMPS build with ML-MACE, and your own model file. The test cases below need neither.
- No API keys, licences or GPU are needed for the test cases.

## Test cases with known answers

```bash
export MLIP_D3_LMP=/path/to/lmp    # a LAMMPS binary with pair_style dispersion/d3
python mlip_d3.py selftest
```

The self-test writes an 8-atom C/N/H geometry (defined in the script) and compares the D3(BJ) dispersion energy from LAMMPS with tad-dftd3, using the same damping parameters. A check passes when the two agree within 0.5 %. Expected output ends with `SELFTEST: ALL PASS`.

| Check | Parameters | tad-dftd3 (reference) | LAMMPS (tested) | Difference |
|---|---|---|---|---|
| [1] PBE-D3(BJ) | s6 = 1, s8 = 0.787810, a1 = 0.428894, a2 = 4.440730 | -0.12878422 eV | -0.12876974 eV | 0.0113 % |
| [2] r2SCAN-D3(BJ) | s6 = 1, s8 = 0.78981345, a1 = 0.49484001, a2 = 5.73083694 (doi:10.1063/5.0041008) | -0.03717055 eV | -0.03717058 eV | 0.0001 % |

Check [2] needs the small r2SCAN patch to LAMMPS described in `SKILL.md`. With stock LAMMPS it reports FAIL and prints the LAMMPS error, while check [1] still runs.

## Using it with a model

```bash
export MLIP_D3_LMP=/path/to/lmp            # LAMMPS that can load the DeePMD plugin
export MLIP_D3_PYENV=/path/to/conda/env    # the Python environment that holds deepmd and torch
python mlip_d3.py sp  --model model.pt2 --data s.data --elements "C N H O" --functional r2scan
python mlip_d3.py sp  --model model.pt2 --data s.data --elements "C N H O" --no-d3
python mlip_d3.py eos --model model.pt2 --data s.data --elements "C N H O" --vrange 0.94 1.06 --npts 9
```

`--elements` must follow the atom-type order of the data file. Choose the D3 flavour that matches the functional the model was trained on (see `SKILL.md`). Before LAMMPS starts, `sp`, `min` and `eos` check that the model and data files exist and that `--elements` gives one element per atom type; when LAMMPS stops, its ERROR lines are printed first.

## Known limits

- r2SCAN-D3 needs a source patch to LAMMPS; stock LAMMPS has no `r2scan` entry for D3.
- Functional names are checked by LAMMPS: an unsupported name stops it with `Functional ... not supported with bj damping function`, which the tool prints.
- No model is included. MLIP runs need your own DeePMD/DPA or MACE model and a LAMMPS build that can load it.
- On a 32 GB GPU, a 2,144-atom DPA4 cell used 22.5 GB, so run one job per GPU at a time.
- Tested on Linux only.

## Licence

MIT (see `LICENSE`).

## Author

Shichuan Sun, Nanyang Technological University, Singapore. Written with Claude Code.
