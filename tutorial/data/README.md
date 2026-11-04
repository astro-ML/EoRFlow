# Tutorial dataset: `eorflow_ps_tutorial.h5`

3000 simulated 21cm lightcones from 21cmFAST, reduced to their power spectra,
neutral-fraction histories and simulation parameters. The file is about 13 MB, and
it is the input for the EoRFlow tutorial.

## Quick start

```python
import h5py

with h5py.File("tutorial/data/eorflow_ps_tutorial.h5", "r") as f:
    ps2d   = f["ps2d"][()]          # (3000, 15, 10, 10)  Delta^2 [mK^2]
    xHI    = f["xHI"][()]           # (3000, 15)
    params = f["params"][()]        # (3000, 6)
    z      = f["ps_redshifts"][()]  # (15,)
    names  = f["param_names"].asstr()[()]
    train  = f["split/train"][()]   # row indices
    val    = f["split/val"][()]
    test   = f["split/test"][()]

x_train, y_train = ps2d[train], xHI[train]
```

String datasets (`param_names`, `param_labels`, `param_units`, `source_file`) are
UTF-8; read them with `.asstr()[()]`. Every dataset has a `description`
attribute, and most also have `units`.

## Contents

N = 3000 simulations, P = 6 parameters, 15 redshifts. Floats are float32.

| Key | Shape | Content |
|---|---|---|
| `ps2d` | (N, 15, 10, 10) | cylindrical power spectrum Δ²(k⊥, k∥) in mK², axes (redshift, k⊥, k∥) |
| `ps1d` | (N, 15, 14) | spherical power spectrum Δ²(k) in mK² |
| `xHI` | (N, 15) | volume-averaged neutral fraction at `ps_redshifts`, in [0, 1] |
| `global_Tb` | (N, 15) | mean brightness temperature of each lightcone chunk [mK] |
| `params` | (N, 6) | simulation parameters, columns as in `param_names` |
| `sim_id` | (N,) int64 | 21cmFAST random seed; unique, so every row can be traced back to its simulation |
| `source_file` | (N,) str | original file, `batch_k/run_j.h5` |
| `ps_redshifts` | (15,) | canonical PS redshifts (EoRFlow's `EORFLOW_REDSHIFTS`) |
| `ps_redshifts_sim` | (N, 15) | each simulation's actual chunk-centre redshifts |
| `k_perp`, `k_par` | (10,) | 2D bin centres [1/Mpc] |
| `k` | (14,) | 1D bin centres [1/Mpc] |
| `param_names`, `param_labels`, `param_units` | (6,) str | 21cmFAST names, LaTeX labels, units |
| `prior_low`, `prior_high` | (6,) | bounds of the uniform prior |
| `split/train`, `split/val`, `split/test` | 2400 / 300 / 300 | fixed, disjoint row indices; `split/total` = N |

## Parameters and prior

All six parameters were drawn independently from uniform priors. Two of them,
T_vir and L_X, are stored and sampled in log10.

| `param_names` | symbol | prior | unit |
|---|---|---|---|
| `HII_EFF_FACTOR` | ζ, ionizing efficiency | [10, 250] | – |
| `ION_Tvir_MIN` | log10 T_vir, minimum virial temperature of ionizing haloes | [4.0, 5.3] | log10 K |
| `L_X` | log10 L_X, soft-band X-ray luminosity per SFR | [38, 42] | log10 erg s⁻¹ M☉⁻¹ yr |
| `NU_X_THRESH` | E_0, X-ray self-absorption threshold | [100, 1500] | eV |
| `OMm` | Ω_m | [0.2, 0.4] | – |
| `M_WDM` | m_WDM, warm dark matter particle mass | [0.3, 10] | keV |

## Simulations and power spectra

- **Simulator.** 21cmFAST v3.4.0 with spin-temperature fluctuations,
  inhomogeneous recombinations and redshift-space distortions. Every run uses a
  200 cMpc box with 140³ cells, and the lightcone starts at z = 5. The other
  cosmological parameters are fixed (Ω_b = 0.049, h = 0.6766, σ_8 = 0.8102,
  n_s = 0.9665). The full fixed configuration is stored as JSON in the root
  attribute `fixed_config`.
- **Power spectra.** Computed with `py21cmfast_tools.calculate_ps` on cubic
  chunks of 140 slices (200 cMpc) centred on the target redshifts
  `linspace(5, 12, 15)`. The 2D spectrum has 10 log-spaced k⊥ bins and 10
  log-spaced k∥ bins; the 1D spectrum has 14 log-spaced bins. The settings are
  stored as JSON in the root attribute `ps_settings`, and the code is in
  `src/data_tools/compute_ps.py`.
- **Neutral fraction.** `xHI` is the 21cmFAST global neutral fraction
  (`global_quantities/xH_box`), averaged and interpolated onto the PS redshifts.
  It is the target that EoRFlow is trained on for reionization-history inference.

## Things to know

- **The first 1D bin is empty.** `k[0] = 0` and `ps1d[..., 0] = 0` in every
  simulation. The bin is kept so the shapes match EoRFlow's `ps1d` mode; drop it
  if you prefer.
- **Zeros are physical.** Once a chunk is fully ionized, its brightness
  temperature and therefore its power spectrum are zero. 39 simulations (1.3 %)
  are already fully ionized over the whole range (`xHI = 0` at every redshift). If you apply a log transform, add a floor first, for example
  `np.log10(ps2d + 1e-3)`.
- **The first redshift is not 5.0.** A 200 cMpc chunk cannot be centred below
  z ≈ 5.2. Its realized redshift varies between 5.19 and 5.24 from simulation to
  simulation, while the other bins agree with `ps_redshifts` to within 0.005.
- **Neighbouring chunks overlap.** The redshifts are spaced by less than the
  200 cMpc chunk length from z ≈ 6.5 upward: about 185 cMpc at z = 6.5, falling
  to 88 cMpc at z = 12. The first two chunks (z = 5.23 and 5.5) overlap as well.
  Neighbouring redshift bins therefore share volume and are not independent.
- **There is no noise.** The power spectra contain no thermal noise and no
  foregrounds. `src/data_tools/add_noise.py` shows how EoRFlow adds SKA noise at
  the lightcone level.

## Provenance

Built by `scripts/make_tutorial_dataset.py`, which drew 3000 simulations
uniformly at random (seed 2026) from 15,158 unique simulations in the EoRFlow
`pure` database (batches 0–3). The split uses seed 1729. Rows are ordered by
source file. The rebuild command and the selection details are in the root
attributes `selection` and `created_by`.

To check the file, the power spectra of randomly chosen rows were recomputed from
the original lightcones. They match the stored values to float32 precision.
