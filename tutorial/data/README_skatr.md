# Frozen SKATR summaries (tutorial 2)

Data for [`eorflow_skatr_tutorial.ipynb`](../eorflow_skatr_tutorial.ipynb): 360-dimensional
summaries of 21cm lightcones from a frozen, self-supervised vision transformer
([SKATR](https://arxiv.org/abs/2410.18899)), for two simulators. They are used in
[Pietschke et al. 2026](https://arxiv.org/abs/2608.26354).

| file | simulator | rows | size |
|---|---|---|---|
| `loreli_skatr_clean.npz` | Loreli II, noiseless | 7667 | 12 MB |
| `loreli_skatr_noisy.npz` | Loreli II, SKA-AA\* thermal noise + foreground wedge | 7667 | 12 MB |
| `21cmfast_skatr.npz` | 21cmFAST, noiseless | 67 325 | 107 MB |

The files are not stored in this repository. They are available from
[heiBOX](https://heibox.uni-heidelberg.de/d/d8fee996ff6b48dfbbda/), and the notebook downloads
them into `data/skatr/` on first use. A single file can also be fetched directly:

    wget -O loreli_skatr_clean.npz "https://heibox.uni-heidelberg.de/d/d8fee996ff6b48dfbbda/files/?p=/loreli_skatr_clean.npz&dl=1"

```python
import numpy as np
d = np.load("loreli_skatr_clean.npz")
S = d["summaries"]        # (7667, 360)  float32
X = d["xhi_node"]         # (7667, 10)   neutral fraction at the redshifts d["g_node"]
```

or, ready for training, `SkatrSummaryDataset` in `src/data_tools/data_loader.py`.

## The encoder

A 3-D vision transformer pretrained with a joint-embedding predictive objective (JEPA)
on the 21cmFAST lightcones, without any labels, and used frozen. Lightcones are
downsampled to 32 × 32 × 576 cells (z = 5–13.1) and cut into 4 × 4 × 12 patches, giving 3072 tokens.
The summary is the mean over the 3072 output tokens (hidden dimension 360). Before encoding, |δT_b| is clipped at
1000 mK, then the median is subtracted and a symlog is applied.

Loreli was never seen by the encoder.

## Contents

| key | shape | description |
|---|---|---|
| `summaries` | (N, 360) | frozen SKATR summary |
| `xhi_node` | (N, 10) | volume-averaged neutral fraction at `g_node`; NaN where unknown (see below) |
| `g_node` | (10,) | z = 5.0, 5.6, 6.26, 6.99, 7.78, 8.66, 9.63, 10.69, 11.86, 13.15 |
| `params` | (N, n_p) | simulator parameters |
| `param_names` | (n_p,) | names of the columns of `params` |
| `ids` | (N,) | simulation identifier |
| `los_z` | (576,) | redshift of each line-of-sight slice of the encoder input |
| `source_store` | () | the store the file was built from |

Loreli files only: `split_train` / `split_val` / `split_test` (5866 / 651 / 1150 rows,
the split of the paper). The clean and noisy files contain the same simulations in the
same order, with identical ids, targets, parameters and splits.

21cmFAST only: `pretrain_train_idx` (60 593 rows the encoder was pretrained on) and
`pretrain_unseen_idx` (6732 rows it never saw). Report held-out results on the unseen
rows. Also `xhi_sdc` / `g_sdc`, the neutral fraction at the three SKA Data Challenge 3b
band centres.

## Parameters

- **Loreli** (5): `f_X` X-ray luminosity fraction; `tau` gas-to-star conversion timescale
  (not the optical depth); `r_H` hard X-ray fraction; `logMmin` minimum halo mass;
  `f_esc_post` escape fraction of ionizing photons.
- **21cmFAST** (6): `f_esc10`, `f_star10`, `alpha_esc`, `alpha_star`, `logLX`, `E0`.

The two parameter sets are not comparable. The neutral fraction is defined the same way
in both, which is what makes cross-simulator tests possible.

## Caveats

- **Unreliable Loreli rows.** 336 Loreli simulations stopped before reionization ended
  (above z = 5). Their lightcone is zero-filled below the stopping redshift, which
  wrongly asserts "no signal", and their xHI there is unknown. These are exactly the rows
  with a NaN in `xhi_node`, and `SkatrSummaryDataset` drops them by default.
- **The end of the signal encodes the end of reionization.** Every simulation is
  zero-filled after reionization ends, so the redshift where the signal vanishes is an
  almost direct readout of the end of reionization (for Loreli, this end redshift tracks
  z_90 − 0.22 with Spearman correlation 1.000). This is physical, and 21cmFAST behaves the
  same way, but it gives the summary a direct route to xHI at low redshift.
- **Different kinds of histories.** In Loreli, reionization is fast and late: essentially
  all simulations are neutral at z ≳ 9, and xHI drops steeply between z ≈ 8 and 5. The
  21cmFAST histories are more gradual and more diverse: some finish before z = 10, about
  half are still more than half neutral at z = 5, and 23 % are fully ionized (xHI = 0
  exactly) at z = 5. Loreli's xHI never reaches exactly 0 (minimum ≈ 0.009).
- **Shared redshift grid.** Loreli lightcones were regridded onto the 21cmFAST comoving
  line-of-sight grid before encoding, so `los_z` is identical in all files.
- **Noise.** Clean and noisy Loreli differ only in the noise (one mock SKA-AA\* thermal
  noise and foreground-wedge realization). The preprocessing is identical.
