# Union3 data

Taken from the public Union3 release, <https://github.com/rubind/union3_release> (MIT licence, © 2024 David Rubin).
Please cite Rubin et al. 2023, *Union Through UNITY: Cosmology with 2,000 Supernovae Using a Unified Bayesian Framework*.

| File | What it is |
|---|---|
| `union3_salt.csv` | m_B, x1, c with their 3 × 3 covariance for 2087 supernovae, converted by `tools/union3_to_sncov.py` |
| `union3_calib_derivs.npz` | how 517 systematic errors shift m_B, x1 and c of each supernova (1σ) |
| `union3_config.yaml` | settings that switch off the terms Union3 already includes, so that nothing is counted twice |
| `mu_mat_union3_cosmo=2_mu.fits` | the published distances in 22 redshift bins with their inverse covariance matrix, unchanged; used by a test |

Build the matrix from the main folder of the project (2087 × 2087, about half a minute, longer on a busy computer):

```powershell
sncov build external/union3/union3_salt.csv -c external/union3/union3_config.yaml -o results_union3
```

Result: a valid matrix, χ²/dof ≈ 1.04.

## How the files were made

The release holds the supernovae in a Python pickle. Loading a pickle can run code, so sncov never does it. The conversion
script uses an unpickler that allows only NumPy arrays and stops at anything else:

```powershell
python -I tools/union3_to_sncov.py "<release>/inputs_….pickle" external/union3
```

Union3 keeps outliers, and its samples scatter by very different amounts. The settings therefore fit σ_int per sample
(`sigma_int: fit`), as Union3's own analysis does.
