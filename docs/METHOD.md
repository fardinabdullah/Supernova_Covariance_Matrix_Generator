# Method: the mathematics and the code

This document gives every formula sncov uses, its source and its place in the code. The same calculations with real
numbers, followed down to single cells of the matrix, are in [sncov_cell_by_cell.pdf](sncov_cell_by_cell.pdf).

**Notation.** N supernovae, index i, j. Magnitudes and distance moduli in mag, covariances in mag², velocities in km/s.
Bold letters are vectors and matrices.

**The two routes.**

| | SALT (standard) | Direct (MLCS2k2) |
|---|---|---|
| Light curves give | m_B, x₁, c (section 3) | the distance μ (section 4) |
| Matrix 1, the covariance of (m_B, x₁, c) | yes (section 9) | not needed |
| α and β | fitted with Matrix 1, or published (section 9) | not needed |
| Distance | Tripp relation (section 6) | from the fit |
| Matrix 2, the covariance of the distances | sections 7, 8, 10 | sections 7, 8, 10 |
| Use | any redshift | nearby supernovae, z < 0.15 |

---

## 1. Why a covariance matrix?

Distances of supernovae are compared with a model μ(z; θ) through

> χ²(θ) = **r**ᵀ **C**⁻¹ **r**,  rᵢ = μᵢ − μ_model(zᵢ; θ)

If the errors were independent, **C** would be diagonal. They are not: all supernovae of one telescope share its
calibration, and all supernovae share the same redshift system and dust map. Shared errors appear as **off-diagonal**
elements. Leaving them out makes every error bar derived from the distances too small. That is why the published
samples (JLA, Pantheon+, DES-SN5YR, Union3) come with an N × N matrix

> **C** = **C**_stat + **C**_sys

sncov builds this matrix for new data. It ends there: fitting a model of the universe is the task of the user.

---

## 2. From the files to one table  (`readers.py`, `schema.py`)

1. **Format.** `readers.load()` decides by extension and then by content:
   - `VARNAMES:` lines → SNANA FITRES; `VARLIST:` + `OBS:` → SNANA light curve;
   - an integer N followed by N² numbers → Pantheon `.cov` matrix;
   - a square block of numbers → matrix, but only if it is symmetric;
   - otherwise a table: separator and header are recognised; without a header the number of columns picks a known layout;
   - FITS, ECSV, VOTable, IPAC, HDF5, Parquet, Excel and JSON are read with Astropy or pandas; zip archives are unpacked safely.
2. **Column names.** `schema.map_columns()` looks up each name in the dictionary `ALIASES`. The first alias listed wins, so
   `zHD` is preferred to `zCMB`, and `zCMB` to `z`. A mapping given by the user always wins.
3. **Level.** `schema.detect_level()` finds out what the table holds: A (time, filter, flux or magnitude, error),
   B (z, m_B or x₀, x₁, c and their errors) or C (z, μ, σ_μ).
4. **Redshift frame** (`cosmo.helio_to_cmb`). The expansion of the universe is measured in the rest frame of the cosmic microwave
   background. When only heliocentric redshifts are given, the motion of the Sun is taken out:

   > 1 + z_CMB = (1 + z_hel) · (1 + v cos θ / c)

   v = 369.82 km/s, and θ is the angle between the supernova and the direction of this motion (RA 167.942°, Dec −6.944°; Planck
   Collaboration 2020). At z = 0.02 this changes a distance by up to 0.13 mag. Without a sky position the redshift is used as
   it is, and the report says so.

## 3. Light curves → m_B, x₁, c  (`lightcurve.py`, `filters.py`)

The SALT model (Guy et al. 2007; SALT3: Kenworthy et al. 2021) describes the spectrum of a Type Ia supernova as

> F(p, λ) = x₀ [ M₀(p, λ) + x₁ M₁(p, λ) ] · 10^(−0.4 · c · CL(λ))

p is the phase and λ the wavelength in the rest frame, M₀ and M₁ are trained spectra, CL is the colour law. x₀ is the
amplitude, x₁ the stretch and c the colour. The expected flux in a filter with transmission T is

> f = Σ F(p, λ/(1+z)) / (1+z) · T(λ) · λ Δλ / (h c)  divided by the same sum for the reference spectrum (AB: 3631 Jy)

`fit_one()` then does the following for each supernova:

1. The names of the filters are matched with curves known to sncosmo (`resolve_band`) or with the curves of the user
   (`filters.py`: wavelength and photon transmission; only shape and position matter, not the height). Filters outside
   3000–8000 Å in the rest frame are left out.
2. z is fixed to the heliocentric redshift, and Milky Way dust is applied (CCM89, R_V = 3.1, E(B−V) = MWEBV).
3. χ² = **d**ᵀ **W** **d** is minimised over (t₀, x₀, x₁, c) with iminuit, where **d** = measured − expected flux. First all points are
   used, then those between −15 and +45 days with the model error included: **W** = (diag(σ²) + **C**_model)⁻¹. This is repeated until
   no parameter moves by more than 10 % of its error.
4. The covariance of the parameters is 2 · (∂²χ²/∂p∂q)⁻¹.
5. The amplitude becomes the peak magnitude: m_B = −2.5 log₁₀ x₀ + 10.635. With J = ∂m_B/∂x₀ = −2.5 / (ln 10 · x₀):

   > σ²(m_B) = J² σ²(x₀),  Cov(m_B, x₁) = J · Cov(x₀, x₁),  Cov(m_B, c) = J · Cov(x₀, c)

   The published samples use the scale of SNANA, whose model files carry `MAG_OFFSET: 0.27`. So x₀ is first multiplied by
   10^(0.4 · 0.27) = 1.28233 (`snana_mag_offset`; 0 keeps the scale of sncosmo and JLA). All m_B shift together; errors and matrix do not change.
6. χ², degrees of freedom and the fit probability P = 1 − F_χ²(χ², dof) are recorded.

## 4. Light curves → distances directly  (`direct.py`)

MLCS2k2 (Jha, Riess & Kirshner 2007) is trained on supernovae with known relative distances. Its fit therefore contains the
distance modulus μ itself, and α and β are not needed. The parameters are μ, the shape Δ (Δ > 0: fades fast, faint), the dust of
the host galaxy A_V ≥ 0 (R_V = 1.9) and the time of the peak t₀.

**The distance is solved exactly.** Let uₖ be the expected flux of observation k for μ = 0, fₖ the measured flux and sₖ its error.
The expected flux is A · uₖ with A = 10^(−0.4 μ). For fixed (t₀, Δ, A_V):

> S_uf = Σ uₖ fₖ / sₖ²,  S_uu = Σ uₖ² / sₖ²,  A = S_uf / S_uu
> μ = −2.5 log₁₀ A,  σ_μ = 1.0857 / (A √S_uu),  χ² = Σ (fₖ/sₖ)² − S_uf² / S_uu

**The other three are summed.** On a grid of (t₀, Δ, A_V) each point g gets the weight

> w_g = exp(−χ²_g / 2) · σ_μ,g · exp(−A_V / 0.33)  (half of it on the edges of the grid)

The last factor is the expectation that little dust is more common than much dust (`direct_av_scale`). Mean and covariance of (μ, Δ, A_V)
are the weighted mean and scatter over the grid, plus the mean of σ²_μ for μ. It is a plain sum: no random numbers, the same answer every time.

**Error of the model.** s² = σ² + (0.4 ln 10 · e · best model flux)², with e = 0.05 mag (`direct_model_err`), twice that before day −7, after
day +30 and outside 4000–7000 Å in the rest frame.

**In Matrix 2** the variance of μ takes the place of the light-curve term of section 7.1. The effect of an error of the Milky Way dust map
is found by repeating the fit with more dust (`dmu_debv`). The zero point of these distances is a convention, so they are not mixed with
distances of another method. Beyond z = 0.15 they drift against SALT by 0.1 to 0.2 mag; the tool warns about it.

## 5. Quality cuts and duplicates  (`quality.py`)

- **Cuts** (standard practice): |x₁| < 3, −0.3 < c < 0.3, σ(x₁) < 1.5, σ(t₀) < 2 days, fit probability > 0.001. Rows without a redshift, value
  or error are always removed (unless a supplied matrix holds the errors). A blank covariance or redshift error keeps the row and is
  listed. Every removed supernova is written to `removed_by_cuts.csv` with the reason.
- **Marks for missing values** (−1, −9, −999, 99 and similar) are read as blank cells before anything is calculated (`schema.POSSIBLE`).
- **Duplicates.** One supernova observed by two surveys gives two rows. They are found by name, or by position (≤ 1″) and |Δz| ≤ 0.001. Their
  errors are not independent (section 7.3). Peak dates more than 10 days apart, or one name with |Δz| > 0.02, mean two supernovae. In
  Pantheon+ the peak dates of one supernova differ by at most 5 days; two supernovae in one galaxy of the DES sample by at least 17.

## 6. Distances: the Tripp relation  (`standardize.py`)

> μᵢ = m_B,i − M + α x₁,ᵢ − β cᵢ + δ_host,i − δ_bias,i

(Tripp 1998.) M is the absolute magnitude; it shifts all distances together and does not change the matrix.

- δ_host = γ · [S(log M★) − ½], S = step at `mass_step`, or 1 / (1 + e^(−(log M★ − step)/τ)) for τ > 0. Standard: γ = 0.
- δ_bias is the correction of selection effects, used when a `biasCor_mu` column exists.
- Level C: μ is taken from the file, or μ = m_b_corr − M.

## 7. Statistical covariance  (`covariance.build_statistical`)

### 7.1 Light-curve errors

**η**ᵢ = (m_B, x₁, c)ᵢ has the 3 × 3 covariance Σᵢ. μ is linear in **η**ᵢ with **a** = (1, α, −β), so

> σ²_lc,i = **a**ᵀ Σᵢ **a** = σ²(m_B) + α² σ²(x₁) + β² σ²(c) + 2α Cov(m_B,x₁) − 2β Cov(m_B,c) − 2αβ Cov(x₁,c)

A supplied 3N × 3N covariance **C**_η of all parameters is used as **A** **C**_η **A**ᵀ, where row i of **A** holds (1, α, −β) at the place of supernova i.

- **Repair.** Printed catalogue values are rounded, and some Σᵢ are then impossible (Pantheon+: 14 rows with |ρ| > 1). `repair_blocks()` replaces
  only these with the nearest valid matrix and lists them.
- **x₀.** Catalogues may give m_B but the covariances of x₀. `ensure_mb()` converts them with J of section 3. Leaving them out would lose the strong
  correlation of m_B and c, typically +0.75.

### 7.2 Further terms on the diagonal

| Term | Formula | Origin |
|---|---|---|
| intrinsic scatter | σ²_int, 0.10² or per survey | supernovae differ by about 0.1 mag after all corrections |
| lensing | (0.055 z)² | mass along the line of sight (Jönsson et al. 2010) |
| velocity | [ (dμ/dz) (1+z) σ_v / c ]² | galaxies move, σ_v = 250 km/s or a `VPECERR` column |
| redshift error | [ (dμ/dz) σ_z ]² | quoted error |
| bias correction | σ²_bias | when given |
| floor | `uncertainties.floor`² | optional |

> dμ/dz = (5 / ln 10) · [ 1/(1+z) + c / (H₀ E(z) D_C(z)) ]  (`cosmo.dmu_dz`; near z = 0 it is 5 / (z ln 10))

- **No double counting.** Some catalogues fold the velocity into the redshift error (Pantheon+ `zHDERR`). With `zerr_includes_vpec: auto` this is
  assumed when the median redshift error times c exceeds 100 km/s; then no separate velocity term is added.
- **Error model of a survey** (`use_survey_error_model`): variance = COVSCALE · σ²_lc + COVADD + redshift term. COVADD replaces scatter,
  lensing and the error of the bias correction.
- **Level C:** the quoted σ_μ is normally the total error, so nothing is added (`level_c_err_is_total`).

### 7.3 One supernova observed twice

Two measurements a and b of one supernova share its scatter, its lensing and its velocity; only the measurement noise is independent:

> C_ab = σ_int,a σ_int,b + σ_lens,a σ_lens,b + σ_v,a σ_v,b

If the redshift error already contains the velocity, σ_v is limited to the redshift error. For distance tables the shared part is limited to 90 % of
the quoted variance (`MAX_SHARED_FRACTION`), because the quoted error may be smaller than these terms.

### 7.4 Fitting the scatter  (`sigma_int: fit`, `scatter.py`)

For each survey s the scatter is chosen so that its distances scatter as much as their errors say (Conley et al. 2011, Betoule et al. 2014):

> Σ_{i in s} rᵢ² / (vᵢ + σ_s²) = N_s − p_s

vᵢ is the variance without scatter and p_s the share of the survey in the fitted parameters. The matrix is rebuilt until no σ_s changes by more than
0.001 mag. Values stay within `sigma_int_bounds` (0 to 0.3); surveys with fewer than 5 supernovae use the value of the full set. σ_int and α, β depend on each
other, so both fits are repeated in turn until no σ_int changes by more than 0.002 mag (at most 6 times).

## 8. Systematic covariance  (`systematics.py`)

### 8.1 One rule for every shared error

Move the source k by 1σ, calculate every distance again and note the changes Δ**μ**_k. To first order

> **C**_sys = Σ_k s_k² Δ**μ**_k Δ**μ**_kᵀ

(Conley et al. 2011, Betoule et al. 2014, Brout et al. 2022). Cell (i, j) is therefore the product of the two shifts, summed over the sources.

| `type` | Δμᵢ for 1σ | Note |
|---|---|---|
| `calibration` | σ_ZP (∂m_B/∂ZP − β ∂c/∂ZP) for the supernovae of one survey, else 0 | one source per survey |
| `redshift` | (dμ/dz)ᵢ · σ_z | mostly low z |
| `mwebv` | f · E(B−V)ᵢ · (R_B − β) | m_B fainter by R_B δE, c redder by δE; direct method: f · E(B−V)ᵢ · `dmu_debv` |
| `biascor` | f · δ_bias,i | |
| `parameter` | μᵢ(p + σ_p) − μᵢ(p), p = α, β, γ, M or the mass step | β: −σ_β cᵢ |
| `column` | given in a column of the table | |
| `matrix` | — | an N × N matrix, added as it is |
| `eta_derivatives` | Δm_B + α Δx₁ − β Δc from an N × 3 × K table | the 517 sources of Union3 |
| `alpha_beta_blocks` | — | the six matrices of JLA |

A source without its data is **skipped and reported**, never approximated.

### 8.2 The errors of α and β

- **Published α, β** (`alpha_err`, `beta_err`): their errors are new information and shared by all supernovae: Δμᵢ = σ_α x₁,ᵢ and Δμᵢ = −σ_β cᵢ.
- **Fitted α, β:** no term is added. Their errors come from the measurement errors that are already in the matrix, so a term would count them twice. In 150
  simulated surveys with α and β fitted each time, the squares of the true distance errors were 0.981 ± 0.010 of Matrix 2; with an extra term they would be 0.963.

## 9. Matrix 1 and the fit of α and β  (`etacov.py`, `paramfit.py`)

**Matrix 1.** Before α and β are known, all terms are kept for the measured parameters. The covariance of (m_B, x₁, c) of all supernovae is 3N × 3N and is stored
as six N × N blocks (Betoule et al. 2014, Eq. 11):

> **C**_μ(α, β) = **V**₀ + α² **V**_a + β² **V**_b + 2α **V**₀a − 2β **V**₀b − 2αβ **V**_ab

- light-curve errors: (V₀)ᵢᵢ += σ²(m_B), (V_a)ᵢᵢ += σ²(x₁), (V_b)ᵢᵢ += σ²(c), (V₀a)ᵢᵢ += Cov(m_B,x₁), (V₀b)ᵢᵢ += Cov(m_B,c), (V_ab)ᵢᵢ += Cov(x₁,c);
- a shared error that moves (m_B, x₁, c) by (**d**_m, **d**_x, **d**_c): **V**₀ += **d**_m **d**_mᵀ, **V**_a += **d**_x **d**_xᵀ, **V**_b += **d**_c **d**_cᵀ, **V**₀a += (**d**_m **d**_xᵀ + **d**_x **d**_mᵀ)/2, and so on;
- everything that acts on μ itself (scatter, lensing, velocity, redshift, duplicates) goes into **V**₀.

With the α, β of the run the blocks give Matrix 2 back to 10⁻¹⁵. This is checked in every run.

**The fit.** α and β are the values with the smallest

> χ² = **r**ᵀ **C**_μ(α, β)⁻¹ **r**,  rᵢ = m_B,i − M + α x₁,ᵢ − β cᵢ + δᵢ − μ_th(zᵢ; Ω_m)

- The matrix is built and factorised again for every trial. ln det **C** is not added, as in JLA.
- M and Ω_m are free too, so that they cannot bias α and β. They are by-products and not reported as results. M is solved exactly in every trial. Ω_m is free
  when the redshifts reach 0.3. If it runs to a limit of 0.01–0.99, the supernovae cannot tell it; it is then held at 0.3 and the report says so.
- H₀ = 70 km/s/Mpc is a fixed number; any other value changes only M.
- At least 20 supernovae are needed. Those with z ≤ 0.01 are not used for the fit but stay in the matrix.
- Then μ and Matrix 2 are built again with the fitted α and β. The values in the settings are only starting values.
- When new data are merged with a published sample, α and β of the settings are used, because both samples need the same values.

**The search** (`minimise.py`). With **s** = **C**⁻¹**r** and **h**_p = ∂**r**/∂p − (∂**C**/∂p) **s** the derivatives of χ² are exact:

> ∂χ²/∂p = 2 **s**ᵀ ∂**r**/∂p − **s**ᵀ (∂**C**/∂p) **s**
> ∂²χ²/∂p∂q = 2 **h**_pᵀ **C**⁻¹ **h**_q − **s**ᵀ (∂²**C**/∂p∂q) **s** + 2 **s**ᵀ ∂²**r**/∂p∂q

The trust-region Newton method of SciPy finds the minimum with these in about five trials. The covariance of (α, β, Ω_m, M) is 2 (∂²χ²)⁻¹ at the minimum.

**Check.** JLA with its published blocks: α = 0.1413 ± 0.0064, β = 3.103 ± 0.081 (published 0.141 ± 0.006, 3.101 ± 0.075).

## 10. Assembly, validation and repair  (`covariance.build_covariance`, `validation.py`)

> **C** = Σ statistical parts + Σ systematic parts,  then **C** ← (**C** + **C**ᵀ)/2

`validate()` checks that **C**

- is finite and symmetric: |Cᵢⱼ − Cⱼᵢ| / √(Cᵢᵢ Cⱼⱼ) < 10⁻⁵, so that matrices stored as rounded text pass;
- has a positive diagonal, correlations within [−1, 1] and only positive eigenvalues;
- has a Cholesky factorisation. The condition number λ_max/λ_min is reported.

If rounding or an external matrix leaves negative eigenvalues, `nearest_psd()` gives the nearest valid matrix (Higham 1988): **C** = **V** Λ **V**ᵀ, each λ raised to at least
ε λ_max, and the matrix built again. The change is always reported.

## 11. Merging with a published sample  (`merge.py`)

> **C**_merged = [ **C**_base  **X** ; **X**ᵀ  **C**_new ],  **X** = Σ_k Δ**μ**_k(base) Δ**μ**_k(new)ᵀ

Both blocks on the diagonal stay as they are. The cross block holds only the errors both samples share: the redshift offset, the dust map, M, and a calibration where the
names of the surveys match.

## 12. Consistency check  (`cosmo.fit_cosmology`)

The check asks whether the distances scatter around a smooth curve as much as their errors say. The curve is flat ΛCDM or wCDM:

> D_C(z) = (c / H₀) ∫₀ᶻ dz′ / E(z′),  E² = Ω_m (1+z)³ + (1 − Ω_m)(1+z)^(3(1+w)),  μ = 5 log₁₀[ (1 + z_hel) D_C(z) / 10 pc ]

χ² is minimised over Ω_m, a common shift ΔM (and w) with the search of section 9. **It tests the matrix; it is not a measurement of the universe.**

- **Passed** when |χ²/dof − 1| ≤ max(0.2, 3 √(2/dof)). Ω_m is marked when it lies outside 0.2–0.45.
- **Ω_m held at 0.3** with fewer than 20 supernovae, with z_max < 0.3, for direct distances, and when the best value lies at a limit. Then only
  ΔM = **1**ᵀ**C**⁻¹**d** / **1**ᵀ**C**⁻¹**1** is fitted, **d** = μ − μ_model. χ²/dof still tests the errors.

## 13. Reproducibility  (`pipeline.py`, `export.py`, `report.py`)

Every run writes `config_used.yaml` (repeating the run with it gives the same matrix bit for bit, tested), `provenance.json` (SHA-256 of every input
file, versions of all libraries, date, log), `validation.json` and `report.html`. Every step is timed (`timing.py`); Union3 (2087 supernovae with fitted
scatter) takes about half a minute on a laptop.

## 14. How we know it is right

[VERIFICATION.md](VERIFICATION.md) describes all checks and their results. Every formula above has a test with an independently calculated
value; [REQUIREMENTS.md](REQUIREMENTS.md) lists them.

## 15. Pantheon+ in detail  (Brout et al. 2022, Scolnic et al. 2022)

The public release (1701 light curves and the 1701 × 1701 matrix) was used in two independent ways. `tests/test_real_world.py` repeats both when the
files are in `demo/D_merge_with_pantheon/`.

**Published distances and matrix, z > 0.01.** sncov selects the same **1590** supernovae as the published analysis. The consistency check
gives **Ω_m = 0.332 ± 0.018**; the published value is **0.334 ± 0.018**.

**Everything rebuilt from the SALT parameters.**

| | standard errors of sncov | with Pantheon+'s error model and systematics |
|---|---|---|
| size of the errors, ours / published: median (68 %) | 1.051 (0.830–1.220) | 0.985 (0.973–0.997) |
| correlation of the off-diagonal cells | 0.11 | 0.995 |

- Distances: 0.0018 mag scatter around the published ones, apart from a common shift. Light-curve errors: median ratio 1.0004 to `m_b_corr_err_RAW`.
- With the error model, variance = COVSCALE · light-curve variance + COVADD + redshift term, and the systematic part is the sum of the eight
  published matrices (`tools/compare_with_pantheon.py`). It is supplied, not predicted.
- Remaining differences: COVADD is printed with 3 decimals, and for the 138 pairs of repeated supernovae sncov also shares the velocity error
  (mean 0.020 mag² against 0.012).
- **The general default systematics do not reproduce the published ones.** A survey must supply its own.
- Pantheon+ keeps 159 supernovae (z > 0.01) that fail the standard cuts on fit probability and σ(t₀). For a table that has been selected before, switch
  these two cuts off.

The real data exposed faults that simulations had not: the tolerance for symmetry was too strict for rounded text, covariances given for x₀ were dropped, one name of
the bias column was unknown, a table with SALT parameters *and* distances counted errors twice, and so did velocity errors inside `zHDERR`. All are fixed, each with a test.

## 16. References

| | Used for |
|---|---|
| Betoule et al. 2014, A&A 568, A22 ([arXiv:1401.4064](https://arxiv.org/abs/1401.4064)) | JLA: the two matrices, the six blocks, lensing and velocity terms, the fit of α and β |
| Brout et al. 2022, ApJ 938, 110 ([arXiv:2202.04077](https://arxiv.org/abs/2202.04077)) | Pantheon+: α, β, systematics, published result |
| Cardelli, Clayton & Mathis 1989, ApJ 345, 245 | dust law (CCM89) |
| Conley et al. 2011, ApJS 192, 1 | systematic covariance, scatter per survey |
| Guy et al. 2007, A&A 466, 11 | SALT2 model |
| Hicken et al. 2009, ApJ 700, 331 | CfA3 light curves used for testing |
| Higham 1988, Linear Algebra Appl. 103, 103 | nearest valid matrix |
| Jha, Riess & Kirshner 2007, ApJ 659, 122 ([arXiv:astro-ph/0612666](https://arxiv.org/abs/astro-ph/0612666)) | MLCS2k2 |
| Jönsson et al. 2010, MNRAS 405, 535 ([arXiv:1002.1374](https://arxiv.org/abs/1002.1374)) | lensing 0.055 z |
| Kenworthy et al. 2021, ApJ 923, 265 ([arXiv:2104.07795](https://arxiv.org/abs/2104.07795)) | SALT3 model |
| Planck Collaboration 2020, A&A 641, A1 ([arXiv:1807.06205](https://arxiv.org/abs/1807.06205)) | motion of the Sun |
| Rubin et al. 2023, published in ApJ 2025 ([arXiv:2311.12098](https://arxiv.org/abs/2311.12098)) | Union3 |
| Scolnic et al. 2022, ApJ 938, 113 ([arXiv:2112.03863](https://arxiv.org/abs/2112.03863)) | Pantheon+ data |
| Tripp 1998, A&A 331, 815 | distance from m_B, stretch and colour |

Software: Astropy, iminuit, NumPy, pandas, SciPy, sncosmo.
