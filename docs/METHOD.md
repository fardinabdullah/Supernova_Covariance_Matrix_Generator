# sncov — Method: the mathematics and the code

This document explains, step by step, what the toolkit computes and where each step
lives in the code. Notation: N supernovae, index i, j; all magnitudes and distance
moduli in mag, covariances in mag².

---

## 0. Why a covariance matrix?

Cosmology from supernovae compares measured distance moduli μᵢ with a model μ(zᵢ; θ)
through

  χ²(θ) = **r**ᵀ **C**⁻¹ **r**,  rᵢ = μᵢ − μ_model(zᵢ; θ)

If the errors were independent, **C** would be diagonal. They are not: all SNe from one
telescope share its photometric calibration, all SNe share the same redshift system,
dust maps, bias corrections… These shared errors appear as **off-diagonal** elements.
Leaving them out makes cosmological error bars far too small. That is why every
modern compilation (JLA, Pantheon+, DES-SN5YR, Union3) publishes an N × N matrix

  **C** = **C**_stat + **C**_sys.

`sncov` builds that matrix for any new data set.

---

## 1. From whatever was uploaded to one table  (`schema.py`, `readers.py`)

1. **Format detection.** `readers.load()` decides by extension and then by content:
   - `VARNAMES:` lines → SNANA FITRES; `VARLIST:` + `OBS:` → SNANA light curve;
   - a single integer N followed by N² numbers → Pantheon `.cov` matrix;
   - a square numeric block → matrix, **but only if it is symmetric**. A small
     numeric table is not mistaken for a covariance.
   - Otherwise: a delimited table. The separator (comma, tab, `;`, `|`, whitespace) is
     sniffed, and the header is found by comparing how numeric the first two lines
     are, or from the last `#` comment line (the JLA style). With no header, the
     column count picks a known layout (Union2.1).
   - FITS, ECSV, VOTable, IPAC, HDF5, Parquet, Excel and JSON go through astropy or pandas.
   - Zip archives are extracted safely, with path-traversal protection.
2. **Column mapping.** `schema.map_columns()` normalises every column name (lower
   case, punctuation removed) and looks it up in the alias dictionary `ALIASES`.
   The first alias listed wins, so `zHD` is preferred to `zCMB`, which is preferred
   to `z`. User overrides always win.
3. **Level detection.** `schema.detect_level()` checks which requirement set is met:
   A (time, band, flux/mag, error), B (z, mB or x0, x1, c and their errors) or
   C (z, μ, σμ).

## 2. Level A → B: light-curve fitting  (`lightcurve.py`)

The SALT model (Guy et al. 2007; SALT3: Kenworthy et al. 2021) describes the
spectral flux of a SN Ia as

  F(p, λ) = x₀ [ M₀(p, λ) + x₁ M₁(p, λ) ] · exp( c · CL(λ) )

- p is the rest-frame phase and λ the rest-frame wavelength.
- M₀ and M₁ are trained spectral surfaces, and CL is the colour law.
- x₀ is the amplitude, x₁ the stretch and c the colour.

The model flux in a filter is this spectrum redshifted and integrated through the
bandpass. For each supernova `fit_one()` does the following:

1. Maps the raw band names to sncosmo bandpasses (`resolve_band`). Filters that fall
   outside the model's rest-frame wavelength range at that redshift are dropped.
2. Fixes z to the heliocentric redshift and applies Milky Way extinction
   (CCM89, R_V = 3.1, E(B−V) = MWEBV).
3. Minimises χ² = Σ (f_obs − f_model)² / σ² over (t₀, x₀, x₁, c) with iminuit.
   It fits once on all points, then refits in the rest-frame window −15…+45 d with
   the **SALT model uncertainty** included (`modelcov=True`).
4. Converts x₀ to the peak B-band magnitude using the SNANA convention:

  m_B = −2.5 log₁₀ x₀ + 10.635

  The error is propagated with the Jacobian J = ∂m_B/∂x₀ = −2.5 / (ln10 · x₀):

  σ²(m_B) = J² σ²(x₀),  Cov(m_B, x₁) = J · Cov(x₀, x₁),  Cov(m_B, c) = J · Cov(x₀, c)

  The same Jacobian is applied by `standardize.ensure_mb()` when a level-B table gives x₀
  instead of m_B.
   sncosmo fits are first put on SNANA's scale: SNANA's SALT model files carry `MAG_OFFSET: 0.27`, so
   x₀(SNANA) = x₀(sncosmo) · 10^(0.4·0.27) and m_B is 0.27 mag brighter (`snana_mag_offset`; errors on m_B are
   unchanged). Without this, fitted m_B was 0.25–0.32 mag fainter than Pantheon+'s for the same supernovae.
   Each filter's magnitude system comes from `band_zpsys`, then the file, then `zpsys`. Bands outside
   rest-frame 3000–8000 Å (`rest_wave_range`) are not used.
5. Records χ², the number of degrees of freedom, and the fit probability
   P = 1 − F_χ²(χ², ndof).

## 3. Quality cuts and duplicates  (`quality.py`)

- **Cuts** follow standard cosmology practice: |x₁| < 3, −0.3 < c < 0.3, σ(x₁) < 1.5,
  σ(t₀) < 2 d and P_fit > 0.001. Rows with a missing redshift,
  m_B, x₁, c or μ are always removed, and so are rows whose measurement error is blank, zero or negative
  (unless a supplied matrix already holds the errors). A blank covariance or redshift error keeps the row and
  is listed in the notes. Every
  removed SN is written to `removed_by_cuts.csv` with the reason.
- **Duplicates.** The same supernova observed by two surveys produces two rows. These
  are matched by name, or by sky position (≤ 1″) together with |Δz| ≤ 0.001, using a
  union-find structure. Their errors are not independent (see §5).

## 4. Distances: the Tripp relation  (`standardize.py`)

SNe Ia become standard candles after stretch and colour corrections (Tripp 1998):

  μᵢ = m_B,i − M + α x₁,ᵢ − β cᵢ + δ_host,i − δ_bias,i

- α and β are the stretch and colour coefficients (defaults are the Pantheon+ values
  0.148 and 3.112), and M is the absolute magnitude.
- The host-mass step is δ_host = γ · [S(log M★) − ½]. S is a Heaviside step at
  `mass_step` or, if τ > 0, the sigmoid 1 / (1 + e^{−(log M★ − step)/τ}).
- δ_bias is the selection-bias correction, used when a `biasCor_mu` column exists.

For level-C input, μ is taken directly from the file. If only `m_b_corr` is given,
μ = m_b_corr − M.

## 5. Statistical covariance  (`covariance.build_statistical`)

### 5.1 Light-curve term
Write ηᵢ = (m_B, x₁, c)ᵢ with the 3 × 3 fit covariance Σᵢ (`salt_cov_blocks`).
μ is linear in η: μᵢ = **a**ᵀηᵢ + const with **a** = (1, α, −β). Linear error
propagation therefore gives exactly

  σ²_lc,i = **a**ᵀ Σᵢ **a**
  = σ²(m_B) + α²σ²(x₁) + β²σ²(c) + 2α Cov(m_B,x₁) − 2β Cov(m_B,c) − 2αβ Cov(x₁,c)

(`lc_variance`). If a full 3N × 3N covariance of all η is supplied, as JLA's C_η is,
the general form is used:

  **C**_lc = **A C**_η **A**ᵀ,  **A** = N × 3N, with row i = (…, 1, α, −β, …) at the
  positions of SN i  (`eta_to_mu_cov`).

**Per-SN check.** A covariance Σᵢ must itself be positive semi-definite, but printed
catalogue values are rounded. In the real Pantheon+ table, 14 rows have |ρ| > 1. Such a
block can make **a**ᵀΣᵢ**a** *negative*, which then breaks the whole N × N matrix.
`standardize.repair_blocks()` diagonalises every Σᵢ and replaces only the invalid ones
with their nearest positive semi-definite matrix. The repaired supernovae are listed by
name in the report.

**x₀ covariances.** Catalogues often give m_B and σ(m_B) but quote the covariances
against x₀ (Pantheon+: `COV_x1_x0`, `COV_c_x0`). `ensure_mb()` always converts them with
the Jacobian of §2 when they are missing. Dropping them would ignore the strong m_B–c
correlation, which is typically ρ ≈ +0.75.

### 5.2 Terms added on the diagonal

| Term | Formula | Physical origin |
|---|---|---|
| intrinsic | σ²_int (global or per survey) | residual scatter of standardised SNe Ia (~0.1 mag) |
| lensing | (0.055 z)² | weak-lensing magnification along the line of sight (Jönsson+2010) |
| peculiar velocity | [ (dμ/dz) · (1+z) σ_v / c ]² | galaxy motions add δz = (1+z)v/c; per-SN σ_v from a `VPECERR` column if given, else 250 km/s |
| redshift error | [ (dμ/dz) · σ_z ]² | quoted redshift uncertainty |
| bias-correction error | σ²_bias | when provided |

**Avoiding double counting of σ_v.** Some catalogues fold the velocity error into the
redshift error. Pantheon+ `zHDERR` is ≈ 250 km/s ÷ c, whereas the spectroscopic
measurement error `zHELERR` is only ~2 × 10⁻⁵. Spectroscopic errors alone are far below
100 km/s. So with `zerr_includes_vpec: auto`, a quoted redshift error whose median
exceeds 100 km/s ÷ c is taken to already contain σ_v, and no separate velocity term is
added. The choice is written to the report and can be forced to `true` or `false`.

The redshift derivative is computed analytically (`cosmo.dmu_dz`). In a flat universe
d_L = (1+z) D_C with dD_C/dz = c / (H₀ E(z)), so

  dμ/dz = (5 / ln10) · [ 1/(1+z) + c / (H₀ E(z) D_C(z)) ].

At low z this tends to 5 / (z ln10). That is the familiar result that a 300 km/s
velocity error matters much more at z = 0.01 than at z = 0.5.

For level-C tables the quoted σμ is normally the total statistical error already, so by
default nothing is added (`level_c_err_is_total`).

### 5.3 Duplicate supernovae (off-diagonal)
Two measurements a and b of the same SN share its intrinsic brightness, the lensing
along its line of sight and its peculiar velocity. Only the measurement noise is
independent. Hence

  C_dup,ab = σ_int,a σ_int,b + σ_lens,a σ_lens,b + σ_v,a σ_v,b  (a ≠ b)

This is the treatment used for Pantheon+ duplicates.

### 5.4 Fitting the intrinsic scatter per sample (`sigma_int: fit`, `scatter.py`)
Samples differ in how much unexplained scatter they show (Union3: from about 0.08 to beyond 0.3 mag).
With `sigma_int: fit` the scatter of each sample s is chosen so that its Hubble residuals r have
χ²/dof = 1, as in Conley+2011, Betoule+2014 and Scolnic+2022:

  Σ_{i∈s} r_i² / (v_i + σ_s²) = N_s − p_s

Here v_i is supernova i's variance without intrinsic scatter, and p_s is the sample's share of the fitted
parameters. The matrix is rebuilt and the Hubble diagram refitted until no σ_s changes by more than
0.001 mag (typically 3 iterations). Values are limited to `sigma_int_bounds` (default 0–0.3). Samples with
fewer than 5 supernovae use the value of the full set. A sample at the upper bound usually contains outliers.
On Union3 this gives χ²/dof = 1.04 and Ω_m = 0.349 ± 0.030 (UNITY: 0.356).

## 6. Systematic covariance  (`systematics.py`)

For a systematic source k with uncertainty σ_k, shift the source by +1σ, recompute every
distance, and record the change Δμ_k (an N-vector). To first order its covariance is the
outer product

  **C**_sys,k = s_k² Δμ_k Δμ_kᵀ,  **C**_sys = Σ_k **C**_sys,k

(Conley+2011, Betoule+2014, Brout+2022). Each **C**_sys,k has rank 1, or rank m for m
independent sub-sources. It correlates the SNe that the systematic moves together.

| `type` | Δμᵢ for a 1σ shift | Effect on C |
|---|---|---|
| `calibration` (per survey s) | σ_ZP (∂m_B/∂ZP − β ∂c/∂ZP) · 𝟙[survey_i = s] | a constant block σ² over each survey |
| `redshift` | (dμ/dz)ᵢ · σ_z | correlates all SNe, mostly low z |
| `mwebv` | f · E(B−V)ᵢ · (R_B − β) | m_B is fainter by R_B δE and c redder by δE; Tripp removes β δE |
| `biascor` | f · δ_bias,i | scale error of the bias model |
| `parameter` | μᵢ(p + σ_p) − μᵢ(p) for p ∈ {α, β, γ, step, M} | e.g. β: Δμᵢ = −σ_β cᵢ |
| `column` | supplied per-SN shifts (e.g. from re-running your pipeline) | anything |
| `matrix` | an external N × N matrix added directly | e.g. a published C_cal |
| `eta_derivatives` | Δm_B,k + α Δx₁,k − β Δc,k from per-SN 1σ derivatives of (m_B, x₁, c), array N×3×K | Union3’s 517 systematics; JLA-style calibration derivatives |

A systematic whose inputs are missing (no MWEBV column, for example) is **skipped and
reported**, never silently approximated.

## 7. Assembly, validation and repair  (`covariance.build_covariance`, `validation.py`)

  **C** = Σ stat components + Σ systematic components,  then **C** ← (**C** + **C**ᵀ)/2

`validate()` checks that **C**:
- is finite and symmetric. Symmetry is judged on |Cᵢⱼ − Cⱼᵢ| / √(CᵢᵢCⱼⱼ) < 10⁻⁵, a
  difference in correlation units. Matrices stored as rounded text therefore pass:
  the Pantheon+ file differs by 1.4 × 10⁻⁶ at worst;
- has a positive diagonal;
- has all eigenvalues > 0, i.e. it is positive definite, so **C**⁻¹ and ln det **C** exist;
- admits a Cholesky factorisation;
- has correlations within [−1, 1].

It also reports the condition number λ_max/λ_min.

If rounding or an inconsistent external matrix leaves tiny negative eigenvalues,
`nearest_psd()` returns the closest positive-definite matrix in the Frobenius norm
(Higham 1988). It eigen-decomposes **C** = **V** Λ **V**ᵀ, clips each λ to
ε·λ_max and rebuilds the matrix. The number of clipped eigenvalues and the relative
change are always written to the report.

## 8. Merging with a published sample  (`merge.py`)

  **C**_merged = [ **C**_base  **X** ; **X**ᵀ  **C**_new ],  **X** = Σ_k Δμ_k(base) Δμ_k(new)ᵀ

The diagonal blocks are kept as they are, since the published matrix already contains
the base sample's own systematics. Only the *shared* systematics enter the cross
block: a coherent redshift offset, the dust-map scale, a common calibration
(only where survey labels match) and an M shift. Each is evaluated on the combined
table.

## 9. Cosmology sanity check  (`cosmo.fit_cosmology`)

Flat ΛCDM (or wCDM) distances are computed with

  D_C(z) = (c / H₀) ∫₀ᶻ dz′ / E(z′),  E² = Ω_m (1+z)³ + (1 − Ω_m)(1+z)^{3(1+w)},
  μ = 5 log₁₀[(1 + z_hel) D_C(z_HD) / 10 pc]

using a fine cumulative trapezoid grid, accurate to < 10⁻⁵ mag against astropy. The fit
minimises χ² = **r**ᵀ**C**⁻¹**r** with a Cholesky solve, over (Ω_m, ΔM[, w]). ΔM absorbs
the H₀–M degeneracy. Errors come from the inverse of the numerical Hessian of χ²/2.
This is a consistency test of the matrix: χ²/dof ≈ 1 and a sensible Ω_m. It is not a
cosmological result.

- **Accepted range.** χ²/dof passes when |χ²/dof − 1| ≤ max(0.2, 3√(2/dof)), i.e. within three
  standard deviations of the reduced-χ² distribution, never tighter than 0.2. Ω_m is flagged
  outside 0.2–0.45.
- **Fixed Ω_m.** With fewer than 20 SNe or z_max < 0.3, Ω_m cannot be constrained. It is held at
  the fiducial 0.3 and only ΔM is fitted, analytically: ΔM = 𝟏ᵀ**C**⁻¹**d** / 𝟏ᵀ**C**⁻¹𝟏 with
  **d** = μ − μ_model. χ²/dof (dof = N − 1) still tests the error sizes.
- **Degrees of freedom.** dof = N − 2 for ΛCDM (Ω_m, ΔM) and N − 3 for wCDM.

## 9a. Parameter fit: H₀, Ω_m, w, α, β  (`etacov.py`, `paramfit.py`)

**The matrix before α and β.** For level A and B data every light-curve and systematic term is first
kept in the space of the measured parameters η = (m_B, x1, c). With a = (1, α, −β) a term with
η-covariance blocks contributes aᵀ Σ a to the distance covariance, so the whole matrix splits into six
N × N blocks (JLA, Betoule+2014, eq. 11):

  C_μ(α, β) = V₀ + α² V_a + β² V_b + 2α V₀a − 2β V₀b − 2αβ V_ab

- light-curve errors: (V₀)_ii += σ²_mB, (V_a)_ii += σ²_x1, (V_b)_ii += σ²_c, (V₀a)_ii += C_mB,x1,
  (V₀b)_ii += C_mB,c, (V_ab)_ii += C_x1,c (or the blocks of a supplied 3N × 3N matrix);
- a systematic that shifts η by d = (d_m, d_x, d_c): V₀ += d_m d_mᵀ, V_a += d_x d_xᵀ, V_b += d_c d_cᵀ,
  V₀a += (d_m d_xᵀ + d_x d_mᵀ)/2, and so on (calibration shifts m_B and c, MW dust m_B and c,
  `eta_derivatives` all three);
- everything that acts on μ directly (σ_int, lensing, v_pec, z errors, bias correction, duplicates,
  redshift / host / column / matrix systematics) goes into V₀;
- `parameter` systematics on α or β are dropped, since α and β become fit parameters;
- JLA's published blocks can be loaded with the systematic type `alpha_beta_blocks`.

At the configured α, β the blocks reproduce the matrix of §5–7 to 10⁻¹⁵ (checked on every run).

**Final distances.** μ and C_μ are then rebuilt with the fitted α̂, β̂ (`fit.use_fitted_alpha_beta`), so the configured
values are only starting values. A fitted σ_int is kept from the first pass.

**Calibrators.** A calibrator's residual does not involve its redshift, so the peculiar-velocity, redshift-error and
redshift-shift terms are removed from its rows and columns of V₀ for the fit, and the variance of its independent distance
(`CEPH_DIST_ERR`) is added, fully correlated between SNe with the same host distance. A supplied total matrix is not changed.

**χ².** With u = (m, b), m = M − M_ref and b = 5 log₁₀(H₀/70):

  r = μ_obs(α, β) − m − [μ_th(z; 70, Ω_m, w) − b·h],   h_i = 1 (Hubble flow), 0 (calibrator)

where μ_th of a calibrator is its independent distance (e.g. Cepheid μ), so calibrators fix M and the
Hubble-flow SNe then fix b, i.e. H₀. χ² = rᵀ C(α, β)⁻¹ r, plus ((M − M_p)/σ_M)² with an M prior.
Since r is linear in u, u is solved exactly for every trial of (Ω_m, w, α, β):
(XᵀC⁻¹X + PᵀWP) u = XᵀC⁻¹y + PᵀWp. The outer parameters are minimised with Nelder–Mead (restarted
once), rebuilding and Cholesky-factorising C(α, β) for each trial. As in JLA, ln det C is not added.

**Errors.** The numerical Hessian of χ²/2 in all parameters (outer + linear) is inverted; H₀ = 70·10^{b/5}
and σ_H₀ = H₀ ln10/5 · σ_b. dof = N − n_par (+1 with an M prior).

**Results.** Pantheon+SH0ES (77 calibrators, published matrix): H₀ = 73.53 ± 1.0, Ω_m = 0.332 ± 0.018
(published 73.6 ± 1.1, 0.334 ± 0.018). JLA (published blocks): α = 0.1413 ± 0.0064,
β = 3.103 ± 0.081, Ω_m = 0.294 ± 0.034 (published 0.141 ± 0.006, 3.101 ± 0.075, 0.295 ± 0.034).
75 simulated surveys with calibrators (true H₀ 73): mean 73.08, pull width 1.03. 12 simulated surveys: mean α 0.149, β 3.08, Ω_m 0.294 (truth 0.148, 3.112, 0.3).

## 10. Reproducibility  (`pipeline.py`, `report.py`)

Every run writes:
- `config_used.yaml`, which reproduces the matrix bit for bit (this is tested);
- `provenance.json`, with the SHA-256 of every input file, the versions of all
  scientific libraries, the timestamp, the host and the run log;
- `validation.json` and the self-contained `report.html`.

## 11. How we know it is right  (`tests/`)

- **Analytic checks:** the distance modulus agrees with astropy to 2 × 10⁻⁵ mag; dμ/dz
  matches a numerical derivative to 10⁻⁴; the Tripp variance equals the explicit formula;
  C_η propagation equals the block-wise formula; the x₀ → m_B Jacobian is correct.
- **Structure checks:** per-survey calibration produces blocks of rank equal to the
  number of surveys; a β shift gives Δμ = −σ_β c; duplicate SNe get the shared
  off-diagonal terms.
- **Calibration against truth:** on a simulated sample with known distances, the pulls
  (μ − μ_true)/σ have mean ≈ 0 and standard deviation ≈ 1, and the ΛCDM fit recovers
  the input Ω_m = 0.3 within its error with χ²/dof ≈ 1. Together these show that the
  error model is neither too small nor too large.
- **Light curves:** simulated SALT3 photometry is fitted back, and m_B, x₁ and c are
  recovered within their errors.

## 12. Validation on real data: Pantheon+ (Scolnic+2022, Brout+2022)

The public release (`Pantheon+SH0ES.dat`, 1701 light curves; `Pantheon+SH0ES_STAT+SYS.cov`,
1701 × 1701) was run through sncov in two independent ways.
`tests/test_real_world.py` repeats both whenever the files are in `demo/D_merge_with_pantheon/`.

**Route C: published distances + published matrix, cut z > 0.01.**
sncov selects the same **1590** SNe as the Pantheon+ cosmology analysis. The matrix it
uses is bit-identical to the published sub-matrix and passes every check (condition
number 3 × 10³). The flat-ΛCDM sanity fit gives **Ω_m = 0.332 ± 0.018**. The published
SN-only value is **0.334 ± 0.018**.

**Route B: everything rebuilt from the SALT parameters with generic defaults**
(α = 0.148, β = 3.112, σ_int = 0.10). Results:
- Tripp distances vs. published `MU_SH0ES`: 0.0018 mag scatter, plus a constant offset
  absorbed by M.
- Light-curve error vs. Pantheon's own `m_b_corr_err_RAW`: median ratio **1.0004**,
  68% within ±1.5%.
- Total σ_μ vs. the published diagonal: median ratio 1.05.
- χ²/dof = 0.87, against 0.88 for the published matrix. Ω_m = 0.347 ± 0.018, within 1σ.
- 105 duplicate SNe were correlated, and 14 invalid per-SN blocks were repaired and listed.

The remaining SN-to-SN scatter in σ_μ comes from Pantheon+'s survey-dependent scatter
model (`biasCor_m_b_COVSCALE`, `COVADD`). Per-survey `sigma_int` in the configuration
approximates it.

**Route B with Pantheon+'s own error model and systematics** (`tools/compare_with_pantheon.py`).
`uncertainties.use_survey_error_model: true` uses the survey's per-SN columns:
variance = COVSCALE × light-curve variance + COVADD + velocity term (COVADD replaces σ_int, lensing
and the bias-correction error). The systematic part is the sum of Pantheon+'s eight published
single-systematic matrices, so it is supplied, not predicted. For the 1590 SNe, against the published matrix:

| | default errors | Pantheon+ error model + systematics |
|---|---|---|
| σ ratio ours/published, median (68%) | 1.051 (0.830–1.220) | 0.985 (0.973–0.997) |
| off-diagonal correlation | 0.11 | 0.995 |

Remaining differences: COVADD is printed to 3 decimals only, and for the 138 pairs of repeated SNe
sncov also shares the velocity error (mean covariance 0.020 mag² against 0.012 published). The generic
default systematics do not reproduce the published ones (correlations 0.2–0.5), so a survey must supply its own.

**Quality cuts on curated catalogues.** The default SALT cuts include
fit-probability > 0.001 and σ(t₀) < 2 d. Pantheon+ deliberately keeps SNe that fail
those two cuts (159 at z > 0.01). When re-processing an already-curated published table,
set `cuts.fitprob_min: 0` and a large `cuts.t0_err_max`, or disable cuts. Every removed SN
is always listed in `removed_by_cuts.csv`, so nothing is dropped silently.

The real data exposed five issues that the synthetic tests had not. Each is fixed and
covered by a regression test:
1. the symmetry tolerance was too strict for text-rounded matrices;
2. the `biasCor_m_b` column name was not recognised;
3. m_B covariances quoted against x₀ were dropped;
4. a table with both SALT parameters and published distances, supplied together with its
   own matrix, now uses the distances, so errors are not counted twice;
5. velocity errors folded into `zHDERR` were counted twice.

Per-SN covariance repair and per-SN `VPECERR` support were added at the same time.

## 13. Build time  (`timing.py`)

Every stage is timed (`StageTimer`) and the measured times are shown after the run: in the app (the **Build
time** tile and **Where the time went**), on the command line, in the HTML report and in `provenance.json`
(`timings_s`, `build_s`, `total_s`). No time is predicted beforehand.

For example, Union3 (2087 SNe, σ_int fit) takes about 30 s on a laptop.
