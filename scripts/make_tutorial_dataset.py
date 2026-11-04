#!/usr/bin/env python
"""
Build the compact tutorial dataset of 21cm power spectra.

Collects N simulations from the 21cmFAST "pure" database (one .h5 file per
lightcone, each with a precomputed /ps group, see src/data_tools/compute_ps.py)
into a single, self-describing HDF5 file. Only the small datasets are read;
lightcones are never loaded.

Output layout (float arrays are float32; N sims, P parameters, Z=15 redshifts):

    ps2d              (N, Z, 10, 10)  Delta^2(k_perp, k_par) [mK^2], axes (z, k_perp, k_par)
    ps1d              (N, Z, 14)      spherically averaged Delta^2(k) [mK^2]
    xHI               (N, Z)          volume-averaged neutral fraction at the PS redshifts
    global_Tb         (N, Z)          mean brightness temperature at the PS redshifts [mK]
    params            (N, P)          astrophysical/cosmological parameters
    sim_id            (N,)   int64    21cmFAST random seed of the simulation (unique)
    source_file       (N,)   str      '<batch>/<run>.h5' relative to the source root
    ps_redshifts      (Z,)            canonical PS redshifts used throughout EoRFlow
    ps_redshifts_sim  (N, Z)          actual chunk-centre redshift of each sim's PS
    k_perp, k_par     (10,)           2D PS bin centres [1/Mpc]
    k                 (14,)           1D PS bin centres [1/Mpc] (bin 0 is empty, see attrs)
    param_names, param_labels, param_units   (P,) str
    prior_low, prior_high                    (P,)  uniform prior bounds
    split/train, split/val, split/test       row indices into N (int64), split/total

Example:
    python scripts/make_tutorial_dataset.py \
        --source-root /path/to/data/pure \
        --out tutorial/data/eorflow_ps_tutorial.h5
"""
import argparse
import datetime
import glob
import json
import os
import sys
from multiprocessing import Pool

import h5py
import numpy as np

# Parameters varied in the "pure" database, in output column order.
# (name, group the attribute lives in, LaTeX label, unit, prior low, prior high)
PARAMS = [
    ('HII_EFF_FACTOR', 'astro_params', r'$\zeta$',                         '',                              10.0,  250.0),
    ('ION_Tvir_MIN',   'astro_params', r'$\log_{10} T_\mathrm{vir}$',      'log10(K)',                       4.0,    5.3),
    ('L_X',            'astro_params', r'$\log_{10} L_X$',                 'log10(erg s^-1 M_sun^-1 yr)',   38.0,   42.0),
    ('NU_X_THRESH',    'astro_params', r'$E_0$',                           'eV',                           100.0, 1500.0),
    ('OMm',            'cosmo_params', r'$\Omega_m$',                      '',                               0.2,    0.4),
    ('M_WDM',          '_globals',     r'$m_\mathrm{WDM}$',                'keV',                            0.3,   10.0),
]
VARIED = {(grp, name) for name, grp, *_ in PARAMS}

# Canonical PS redshifts used by EoRFlow (src/data_tools/loreli_data_loader.py,
# src/evaluation/plotting.py). They are the chunk-centre redshifts of
# batch_0/run_0; other sims deviate by < 0.05 (first bin) and < 0.005 (others).
EORFLOW_REDSHIFTS = np.array([
    5.233072, 5.4996195, 6.0014706, 6.4982133, 7.00021, 7.5001707,
    8.000271, 8.499395, 8.997384, 9.501907, 10.002276, 10.500712,
    11.000936, 11.499588, 12.002204,
], dtype=np.float32)

# Settings with which the /ps group was computed (src/data_tools/compute_ps.py).
PS_SETTINGS = dict(
    function='py21cmfast_tools.calculate_ps',
    zs='np.linspace(5.0, 12.0, 15)', box_length=200, box_side_shape=140,
    chunk_size=140, calc_2d=True, calc_1d=True, log_bins=True,
    nbins=10, kpar_bins=10, nbins_1d=14, prefactor_fnc='powerbox.tools.power2delta',
    k_weights='powerbox.tools.ignore_zero_ki', postprocess=True,
    nan_handling='nan -> 0, +-inf -> +-1e10 (no inf present in this dataset)',
)

# Groups holding the fixed simulation configuration (checked to be identical).
CONFIG_GROUPS = ['user_params', 'flag_options', 'cosmo_params', 'astro_params', '_globals']


def _attrs_to_dict(attrs, group):
    out = {}
    for key, val in attrs.items():
        if (group, key) in VARIED:
            continue
        if isinstance(val, np.generic):
            val = val.item()
        elif isinstance(val, np.ndarray):
            val = val.tolist()
        elif isinstance(val, bytes):
            val = val.decode()
        out[key] = val
    return out


def read_one(path):
    """Read the small per-simulation datasets of one source file."""
    with h5py.File(path, 'r') as f:
        g = f['ps']
        rec = dict(
            path=path,
            seed=int(f.attrs['random_seed']),
            version=str(f.attrs.get('version', '')),
            params=np.array([f[grp].attrs[name] for name, grp, *_ in PARAMS], dtype=np.float64),
            ps2d=g['ps2d'][()].astype(np.float32),
            ps1d=g['ps1d'][()].astype(np.float32),
            ps_z=g['ps_redshifts'][()].astype(np.float32),
            k=g['k'][()].astype(np.float32),
            k_perp=g['k_perp'][()].astype(np.float32),
            k_par=g['k_par'][()].astype(np.float32),
            xhi=f['xHI_labels'][()].astype(np.float32),
            global_tb=f['global_Tb'][()].astype(np.float32),
            config={grp: _attrs_to_dict(f[grp].attrs, grp) for grp in CONFIG_GROUPS},
        )
    return rec


def find_candidates(root, batches):
    files = []
    for b in batches:
        found = sorted(glob.glob(os.path.join(root, b, 'run_*.h5')),
                       key=lambda p: int(os.path.basename(p)[4:-3]))
        print(f'  {b}: {len(found)} files')
        files += found
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source-root', required=True, help='directory containing batch_*/run_*.h5')
    ap.add_argument('--batches', nargs='+', default=['batch_0', 'batch_1', 'batch_2', 'batch_3'],
                    help='batch subdirectories to draw from (batch_fid duplicates batch_0/run_0, '
                         'batch_test has no /ps group)')
    ap.add_argument('--out', required=True, help='output .h5 path')
    ap.add_argument('--n', type=int, default=3000, help='number of simulations to select')
    ap.add_argument('--seed', type=int, default=2026, help='seed for selecting simulations')
    ap.add_argument('--split-seed', type=int, default=1729, help='seed for the train/val/test split')
    ap.add_argument('--fractions', type=float, nargs=3, default=[0.8, 0.1, 0.1],
                    metavar=('TRAIN', 'VAL', 'TEST'))
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    if abs(sum(args.fractions) - 1.0) > 1e-9:
        sys.exit('--fractions must sum to 1')
    root = os.path.abspath(args.source_root)

    # ---- select simulations ----------------------------------------------
    print(f'Scanning {root}')
    candidates = find_candidates(root, args.batches)
    if args.n > len(candidates):
        sys.exit(f'requested {args.n} sims but only {len(candidates)} candidates')
    rng = np.random.default_rng(args.seed)
    # draw a few spares in case of unreadable files or duplicate seeds
    n_draw = min(len(candidates), args.n + 50)
    order = rng.choice(len(candidates), size=n_draw, replace=False)
    drawn = [candidates[i] for i in order]

    print(f'Reading {n_draw} files with {args.workers} workers ...')
    with Pool(args.workers) as pool:
        results = pool.map(_safe_read, drawn, chunksize=20)

    records, seen, skipped = [], set(), []
    for path, rec in zip(drawn, results):
        if len(records) == args.n:
            break
        if isinstance(rec, str):
            skipped.append((path, rec))
            continue
        if rec['seed'] in seen:
            skipped.append((path, 'duplicate seed'))
            continue
        problem = _check(rec)
        if problem:
            skipped.append((path, problem))
            continue
        seen.add(rec['seed'])
        records.append(rec)
    for path, why in skipped:
        print(f'  skipped {os.path.relpath(path, root)}: {why}')
    if len(records) < args.n:
        sys.exit(f'only {len(records)} valid sims collected')

    # rows ordered by source file for easy tracing
    records.sort(key=lambda r: (os.path.dirname(r['path']), int(os.path.basename(r['path'])[4:-3])))
    N = len(records)

    # ---- consistency checks -----------------------------------------------
    ref = records[0]
    for key in ('k', 'k_perp', 'k_par'):
        for r in records:
            if not np.array_equal(r[key], ref[key]):
                sys.exit(f'{key} differs between {ref["path"]} and {r["path"]}')
    config = ref['config']
    for r in records:
        if r['config'] != config:
            diff = [(g, k) for g in CONFIG_GROUPS for k in set(config[g]) | set(r['config'][g])
                    if config[g].get(k) != r['config'][g].get(k)]
            sys.exit(f'fixed configuration differs in {r["path"]}: {diff[:10]}')
    versions = sorted({r['version'] for r in records})

    ps_z_sim = np.stack([r['ps_z'] for r in records])
    dz = np.abs(ps_z_sim - EORFLOW_REDSHIFTS).max(axis=0)
    if dz[0] > 0.06 or dz[1:].max() > 0.01:
        sys.exit(f'PS redshifts deviate unexpectedly from canonical ones: {dz}')

    params = np.stack([r['params'] for r in records])
    low = np.array([p[4] for p in PARAMS])
    high = np.array([p[5] for p in PARAMS])
    if (params < low - 1e-6).any() or (params > high + 1e-6).any():
        sys.exit('some parameters fall outside the stated prior bounds')

    # ---- splits ------------------------------------------------------------
    perm = np.random.default_rng(args.split_seed).permutation(N)
    n_train = int(round(args.fractions[0] * N))
    n_val = int(round(args.fractions[1] * N))
    split = dict(
        train=np.sort(perm[:n_train]),
        val=np.sort(perm[n_train:n_train + n_val]),
        test=np.sort(perm[n_train + n_val:]),
    )

    # ---- write ------------------------------------------------------------
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    comp = dict(compression='gzip', compression_opts=6, shuffle=True)
    str_dt = h5py.string_dtype('utf-8')
    with h5py.File(args.out, 'w') as f:
        def ds(name, data, desc, units=None, compress=False, **kw):
            d = f.create_dataset(name, data=data, **(comp if compress else {}), **kw)
            d.attrs['description'] = desc
            if units is not None:
                d.attrs['units'] = units
            return d

        ds('ps2d', np.stack([r['ps2d'] for r in records]),
           'Cylindrically averaged power spectrum Delta^2(k_perp, k_par); axes (sim, redshift, k_perp, k_par)',
           'mK^2', compress=True)
        ds('ps1d', np.stack([r['ps1d'] for r in records]),
           'Spherically averaged power spectrum Delta^2(k); axes (sim, redshift, k). '
           'Bin 0 is empty in every sim (k[0]=0, ps1d[..., 0]=0) and carries no information.',
           'mK^2', compress=True)
        ds('xHI', np.stack([r['xhi'] for r in records]),
           'Volume-averaged neutral hydrogen fraction at ps_redshifts, from 21cmFAST '
           'global_quantities/xH_box (interpolated/averaged to the PS redshifts). '
           'This is the EoRFlow xHI_labels training target.', '', compress=True)
        ds('global_Tb', np.stack([r['global_tb'] for r in records]),
           'Mean 21cm brightness temperature of the lightcone chunk at each PS redshift', 'mK', compress=True)
        ds('params', params.astype(np.float32),
           'Simulation parameters, columns ordered as param_names', compress=True)
        ds('sim_id', np.array([r['seed'] for r in records], dtype=np.int64),
           '21cmFAST random_seed of the simulation; unique per simulation')
        ds('source_file', np.array([os.path.relpath(r['path'], root) for r in records], dtype=object),
           'Source file relative to the original database root', dtype=str_dt, compress=True)
        ds('ps_redshifts', EORFLOW_REDSHIFTS,
           'Canonical redshifts of the PS chunks (EoRFlow EORFLOW_REDSHIFTS); '
           'nominal targets were linspace(5, 12, 15), the first chunk cannot be centred below z=5.23')
        ds('ps_redshifts_sim', ps_z_sim,
           'Actual chunk-centre redshift of each simulation\'s PS (differs from ps_redshifts by '
           f'<= {dz[0]:.3f} in the first bin and <= {dz[1:].max():.4f} elsewhere)', compress=True)
        ds('k_perp', ref['k_perp'], 'k_perp bin centres of ps2d (log-binned)', '1/Mpc')
        ds('k_par', ref['k_par'], 'k_par bin centres of ps2d (log-binned)', '1/Mpc')
        ds('k', ref['k'], 'k bin centres of ps1d; bin 0 is empty (NaN set to 0)', '1/Mpc')
        ds('param_names', np.array([p[0] for p in PARAMS], dtype=object),
           '21cmFAST parameter names, same order as params columns', dtype=str_dt)
        ds('param_labels', np.array([p[2] for p in PARAMS], dtype=object),
           'LaTeX labels for plotting', dtype=str_dt)
        ds('param_units', np.array([p[3] for p in PARAMS], dtype=object),
           'Units of each parameter as stored', dtype=str_dt)
        ds('prior_low', low.astype(np.float32), 'Lower bounds of the uniform prior on params')
        ds('prior_high', high.astype(np.float32), 'Upper bounds of the uniform prior on params')

        g = f.create_group('split')
        g.attrs['description'] = ('Row indices into the N axis. Fixed train/val/test split; '
                                  'same keys as the split .npz read by src/training/train.py')
        g.attrs['seed'] = args.split_seed
        g.attrs['fractions'] = np.array(args.fractions)
        for name, idx in split.items():
            g.create_dataset(name, data=idx.astype(np.int64))
        g.create_dataset('total', data=np.int64(N))

        a = f.attrs
        a['title'] = 'EoRFlow tutorial dataset: 21cm power spectra from 21cmFAST lightcones'
        a['n_sims'] = N
        a['simulator'] = f'21cmFAST {", ".join(versions)}'
        a['box'] = '200 cMpc, 140^3 cells, lightcone from z=5'
        a['prior'] = ('Independent uniform priors on params within [prior_low, prior_high]; '
                      'ION_Tvir_MIN and L_X are stored (and uniform) in log10')
        a['ps_settings'] = json.dumps(PS_SETTINGS)
        a['fixed_config'] = json.dumps(config, sort_keys=True)
        a['z_target'] = np.linspace(5.0, 12.0, 15).astype(np.float32)
        a['selection'] = (f'{N} sims drawn uniformly without replacement (seed={args.seed}) from '
                          f'{len(candidates)} candidates in {", ".join(args.batches)}; rows ordered by source file')
        a['notes'] = ('Zeros in ps1d/ps2d after reionization are physical (Tb=0 when fully ionized). '
                      'Some sims are fully ionized over the whole range (xHI=0 at all redshifts).')
        a['created'] = datetime.date.today().isoformat()
        a['created_by'] = 'EoRFlow/scripts/make_tutorial_dataset.py'

    size = os.path.getsize(args.out) / 1e6
    print(f'Wrote {args.out} ({size:.1f} MB): N={N}, '
          f'train/val/test={len(split["train"])}/{len(split["val"])}/{len(split["test"])}')


def _safe_read(path):
    try:
        return read_one(path)
    except Exception as e:  # noqa: BLE001 -- report and skip unreadable files
        return f'{type(e).__name__}: {e}'


def _check(rec):
    if rec['ps2d'].shape != (15, 10, 10) or rec['ps1d'].shape != (15, 14):
        return f'unexpected PS shape {rec["ps2d"].shape}, {rec["ps1d"].shape}'
    for key in ('ps2d', 'ps1d', 'xhi', 'global_tb', 'params'):
        arr = rec[key]
        if not np.all(np.isfinite(arr)) or (key.startswith('ps') and np.abs(arr).max() >= 1e10):
            return f'non-finite values in {key}'
    if rec['xhi'].shape != (15,) or rec['global_tb'].shape != (15,):
        return 'unexpected label shape'
    return None


if __name__ == '__main__':
    main()
