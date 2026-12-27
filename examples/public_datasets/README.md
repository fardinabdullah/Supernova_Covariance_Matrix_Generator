# Test the tool with public supernova data

Official download links, the settings file for each dataset (in this folder), and the result you should get.
In the web app (`sncov app`): load the settings file in the side panel (**»**, **Load a YAML config**), upload
the data files in **1 · Light curves** (parameters and distances under **No raw light curves?**), click
**Build covariance matrix** and go through the steps.

To download from a GitHub link, open it and save the page under the file name shown (right-click, *Save link as*).
The links were checked on 5 December 2026. The data belong to the teams named below; please cite their papers.

## 1. No download needed

| Data | Files in this repository | Settings | Expected |
|---|---|---|---|
| Simulated light curves, SALT parameters, distances | [`demo/`](../../demo) | see [`DEMO_GUIDE.md`](../../demo/DEMO_GUIDE.md) | 8 and 110 supernovae from light curves, 401 from parameters, 400 from distances; all valid |
| Union3 SALT parameters, converted from the [official release](https://github.com/rubind/union3_release) | `external/union3/union3_salt.csv` | `external/union3/union3_config.yaml` | 2087 supernovae, valid, χ²/dof ≈ 1.04 |

## 2. Download and upload directly

| Data | Download | Settings | Expected |
|---|---|---|---|
| **Pantheon+**, SALT parameters (the tool builds the whole matrix) | [Pantheon+SH0ES.dat](https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat) (0.6 MB) | [`pantheon_salt.yaml`](pantheon_salt.yaml) | 1590 supernovae, valid, χ²/dof ≈ 0.87 |
| **Pantheon+**, distances with the published matrix | the file above and [Pantheon+SH0ES_STAT+SYS.cov](https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov) (33 MB) | [`pantheon_distances.yaml`](pantheon_distances.yaml) | 1590 supernovae, valid, χ²/dof ≈ 0.88 |
| **Union2.1**, distances without column names, with the published matrix | [SCPUnion2.1_mu_vs_z.txt](https://supernova.lbl.gov/union/figures/SCPUnion2.1_mu_vs_z.txt) and [SCPUnion2.1_covmat_sys.txt](https://supernova.lbl.gov/union/figures/SCPUnion2.1_covmat_sys.txt) (6 MB) | [`published_distances.yaml`](published_distances.yaml) | 580 supernovae, valid, χ²/dof ≈ 0.94 |
| **DES-SN5YR low-z**, raw light curves in SNANA FITS (a SALT3 fit to each, about 3 to 7 minutes) | [HEAD.FITS.gz](https://raw.githubusercontent.com/des-science/DES-SN5YR/main/0_DATA/DES-SN5YR_LOWZ/DES-SN5YR_LOWZ_HEAD.FITS.gz) and [PHOT.FITS.gz](https://raw.githubusercontent.com/des-science/DES-SN5YR/main/0_DATA/DES-SN5YR_LOWZ/DES-SN5YR_LOWZ_PHOT.FITS.gz); keep the original names | [`des_lowz_lightcurves.yaml`](des_lowz_lightcurves.yaml) | 225 of 342 supernovae kept, valid, χ²/dof ≈ 1.2 |

The same from the command line, for example:

```
sncov build Pantheon+SH0ES.dat -c examples/public_datasets/pantheon_salt.yaml -o results
```

## 3. Download and prepare with one command

| Data | Download into one folder | Prepare | Then build |
|---|---|---|---|
| **JLA**, SALT parameters and published systematics | [jla_lcparams.txt](https://raw.githubusercontent.com/CobayaSampler/sn_data/master/JLA/jla_lcparams.txt), [v0](https://raw.githubusercontent.com/CobayaSampler/sn_data/master/JLA/jla_v0_covmatrix.dat), [va](https://raw.githubusercontent.com/CobayaSampler/sn_data/master/JLA/jla_va_covmatrix.dat), [vb](https://raw.githubusercontent.com/CobayaSampler/sn_data/master/JLA/jla_vb_covmatrix.dat), [v0a](https://raw.githubusercontent.com/CobayaSampler/sn_data/master/JLA/jla_v0a_covmatrix.dat), [v0b](https://raw.githubusercontent.com/CobayaSampler/sn_data/master/JLA/jla_v0b_covmatrix.dat), [vab](https://raw.githubusercontent.com/CobayaSampler/sn_data/master/JLA/jla_vab_covmatrix.dat) | `python tools/prepare_public_datasets.py jla JLA/jla_lcparams.txt JLA JLA` | `sncov build JLA/jla_lcparams.txt JLA/jla_C_mu_systematic.npy -c JLA/jla_config.yaml -o results` → 740 supernovae, valid, χ²/dof ≈ 0.93 |

## Official releases

- Pantheon+: <https://github.com/PantheonPlusSH0ES/DataRelease> (the published single-systematic matrices are in
  `Pantheon+_Data/4_DISTANCES_AND_COVAR/sytematic_groupings`)
- DES-SN5YR: <https://github.com/des-science/DES-SN5YR>
- Union3: <https://github.com/rubind/union3_release>
- Union2.1: <https://supernova.lbl.gov/union/>
- JLA: <https://github.com/CobayaSampler/sn_data>

χ²/dof near 1 means that the error sizes in the matrix fit the data. The Ωm shown by the app is part of the same
check of the matrix and is not a new measurement.
