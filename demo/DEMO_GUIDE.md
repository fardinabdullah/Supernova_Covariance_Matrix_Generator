# Demo guide: SN Covariance Toolkit

A click-by-click script for the supervisor meeting. Total demo time is about **12 minutes**.
Each step has **what to click** and **what to say**.

---

## Before the meeting (5 minutes, the day before)

1. Double-click **`F:\CMG\Start_SN_Covariance_App.bat`**. A black window opens and your browser
   goes to **http://localhost:8501**.
   - Keep the black window open. Closing it stops the app.
   - If the browser doesn't open by itself, type `localhost:8501` in the address bar.
2. Run through Scenarios 1–4 below once. This also downloads and caches the SALT3 model for
   offline use.
3. Open the folder **`F:\CMG\demo`** in File Explorer. You'll drag files from here into the browser.
4. In the meeting, maximise the browser and zoom to about 110% (Ctrl +) so people can read it.
5. Optional backup: open `F:\CMG\demo\backup_report.html` in a second tab in case the
   network or app has a problem.

| Demo file | Data level | What it shows |
|---|---|---|
| `A_raw_lightcurves.csv` | **A**, raw photometry | 8 supernovae, 3 filters; column names `mjd` / `filter` are recognised automatically |
| `A_raw_lightcurves_SNANA.zip` | **A**, SNANA format | the same data as a zip of SNANA `.DAT` files |
| `B_salt_parameters.FITRES` | **B**, SALT fit results | 405 rows, 3 surveys + follow-up duplicates (SNANA FITRES format) |
| `C_distances_no_header.txt` | **C**, distances | 400 supernovae, **no header line**, like the Union2.1 file |
| `E_H0_from_raw_lightcurves.csv` | **A**, raw photometry | 140 supernovae, 30 of them with Cepheid distances: **H₀ from raw light curves** |
| `survey_config.yaml` | config | per-survey intrinsic scatter and calibration, plus an extra β systematic |
| `D_merge_with_pantheon\` | real data | the published Pantheon+ table and its 1701×1701 matrix |

> To switch between scenarios, press **F5** (refresh). That gives a clean session.

---

## Opening (1 minute)

Show the start page.

> "This is the web interface. On the left is the configuration: every scientific choice (α, β,
> intrinsic scatter, systematics) is visible and adjustable. The main area has four tabs: Data,
> Results, Downloads, and a Method & formats page. The same engine also runs from the command line
> and from Python."

Click the **Method & formats** tab for 10 seconds to show the table of accepted formats, then go
back to **1 · Data**.

---

## Scenario 1: raw light curves, level A (3 minutes)

1. Drag **`A_raw_lightcurves.csv`** into the **"Supernova data"** box.
2. Under **Detected inputs**, click the line *"A_raw_lightcurves.csv … Level A - raw light curves · 8 light curves"*.

> "It recognised by itself that this is raw photometry. The file calls its columns `mjd` and
> `filter`, which were mapped to time and band. If a name isn't recognised, I can choose it from
> these drop-downs. Below is each supernova: 54 points in three filters, plus its redshift."

3. Click **Build covariance matrix**. A progress bar shows *"fitting LC003 (3/8)…"*.

> "For raw data it first fits the standard SALT3 supernova model to every light curve. That gives
> peak brightness, stretch and colour, together with their uncertainties and correlations. Then it
> builds the matrix."

4. When the green message appears, click **2 · Results**.
   - Tiles: 8 supernovae, **Validation passed ✓**.
   - Scroll to **Consistency check**. It says *"Only 8 SNe: Ωm cannot be constrained, held at 0.3;
     χ²/dof still tests the error sizes"*.

> "With only 8 nearby supernovae you can't measure Ωm, and the tool says so rather than printing a
> meaningless number. χ²/dof is still a valid test that the error bars have the right size."

*(Optional: show `A_raw_lightcurves_SNANA.zip`. The same 8 supernovae as SNANA files inside a zip
give the same result.)*

---

## Scenario H0: the Hubble constant from raw light curves (4 minutes)

A blind test. The file was simulated with **H₀ = 73, α = 0.165, β = 2.90, M = −19.32**. The tool's settings
are different (α = 0.148, β = 3.112, M = −19.253, H₀ = 70), so a correct answer can only come from the data.

1. **F5**. Point at α, β and M in the sidebar and note their values. Drop **`E_H0_from_raw_lightcurves.csv`** into the data box.
2. **Build covariance matrix**. It takes about a minute, because 140 light curves are fitted.
3. **2 · Results**, from top to bottom:

| Section | Point at | Say |
|---|---|---|
| Covariance of m_B, x1 and c | the 3 × 3 blocks | "This comes first, straight from the light curves. No α or β in it." |
| Parameter fit | α, β, then H₀ | "α and β are found from the data. H₀ = 73.7 ± 1.1, and the true value is 73." |
| Covariance matrix of μ | the line with α, β | "Only now do we have distances and their matrix, built with the fitted α and β." |

4. Change α to 0.10 and β to 2.5 in the sidebar and build again: H₀ stays the same.

> "The tool never saw the true value. The 30 nearby supernovae have Cepheid distances, which fix the
> brightness M, and the far supernovae then give H₀."

For real data, use the two Pantheon+SH0ES files in `D_merge_with_pantheon\` as **Supernova data** (not as a merge):
H₀ = 73.5 ± 1.0, published 73.6 ± 1.1.

---

## Scenario 2: SALT parameters, level B (4 minutes): the main demo

1. Press **F5**. Open the sidebar with the **»** arrow at the top left if it's hidden.
2. In the sidebar, under **Load a YAML config**, drop **`survey_config.yaml`**. A green
   *"config loaded"* appears.

> "This configuration gives each survey its own intrinsic scatter and calibration uncertainty, and
> adds an uncertainty on β. Every setting is saved with the results, so the matrix can always be
> reproduced."

3. Drag **`B_salt_parameters.FITRES`** into the data box. It's detected as *"SNANA FITRES · Level B · 405 rows"*.
4. Click **Build covariance matrix**. The green message shows how long it took. Then click **2 · Results**: the **Build time** tile and **Where the time went** show the breakdown.

Walk down the page:

| Section | Point at | Say |
|---|---|---|
| Tiles | 401 SNe, 4 removed, Validation passed, condition number | "4 failed the standard quality cuts; they're listed with reasons. The matrix is symmetric and positive definite, so it can be inverted for a likelihood." |
| Heatmap (left) | Matrix drop-down → **sys: calibration** | "Each survey forms a block, because supernovae from one telescope share its calibration error. That's what the off-diagonal terms are." |
| Hubble diagram (right) | colours per survey | "Distance against redshift with error bars. The line is the best fit." |
| Consistency check | χ²/dof ≈ 0.9 ✓, Ωm ≈ 0.33 ✓ | "This tests the matrix. If the errors are right, χ²/dof is about 1, and it is." |
| **Matrix values** | see below | |
| Error budget | bar chart | "Blue is statistical, orange is systematic. Here the light-curve measurement errors and intrinsic scatter dominate." |
| Systematics table | applied ✓ / skipped | "Systematics whose data are missing are skipped and reported, never guessed." |
| Duplicate supernovae (5) | expander | "Five supernovae were observed twice. Their shared errors are correlated automatically." |

**Matrix values (the 10×10 viewer):**
1. *Values* → **covariance**. Point at the diagonal (variances ≈ 0.02–0.04 mag²) and the small
   off-diagonal values.
2. Switch to **correlation**: the diagonal becomes 1.000.
3. **Jump to supernova** → pick a name. The window centres on it.
4. Untick **Diagonal block** and set *First column* to 300 to show an off-diagonal block
   (low-z vs high-z).
5. Open **Values as a table** → **Download this window (CSV)**.

> "The full matrix is 401 by 401, about 160,000 numbers. Here you can read any 10 by 10 part
> exactly, and export it."

---

**Optional, the Union3 test (2087 SNe):** load `external\union3\union3_config.yaml` in the sidebar (it ticks **Fit σ_int per sample**) and upload `external\union3\union3_salt.csv`. It takes about 30 s. The result shows χ²/dof ≈ 1.04 and Ωm ≈ 0.349, against UNITY's 0.356, plus the fitted scatter of all 25 samples.

## Scenario 3: distances with no header, level C (1 minute)

1. **F5**, then drag **`C_distances_no_header.txt`** in.

> "This file has no column names at all, like the Union2.1 release. It's recognised from its
> layout: name, redshift, distance, error."

2. **Build** → **Results**: 400 SNe, passed, χ²/dof ≈ 1.05 ✓.

---

## Scenario 4: merge with real Pantheon+ data (2 minutes)

1. **F5**. Drag **`B_salt_parameters.FITRES`** into the data box.
2. Open **"Merge with a published sample"** (right side):
   - *base table* ← `D_merge_with_pantheon\Pantheon+SH0ES.dat`
   - *base covariance* ← `D_merge_with_pantheon\Pantheon+SH0ES_STAT+SYS.cov` (33 MB, takes a few seconds to upload)
3. **Build** (about 15–20 s, mostly reading the 33 MB Pantheon+ matrix). Use the time to talk:

> "This is the real Pantheon+ release: 1701 light curves and its published 1701 by 1701 matrix.
> New supernovae are added, and the links between the two samples come from the systematics they
> share: the redshift system, the dust maps, and so on."

4. **Results** → scroll to **Merged with published sample**: *1701 base + 401 new → 2102×2102,
   PASSED*.

> "I also validated the tool on Pantheon+ itself. With the published data it selects the same 1590
> supernovae as their paper and gets Ωm = 0.332 ± 0.018. They published 0.334 ± 0.018."

---

## Close: Downloads (1 minute)

Click **3 · Downloads** → **Download everything (zip, …)**. Each button shows its file size.

> "Everything comes out in standard formats: the Pantheon-style .cov, NumPy, FITS and CSV, with
> each component separately. There's also a Hubble table, the error budget, validation and
> provenance files (input checksums and software versions), the exact configuration, and an HTML
> report with all the figures."

---

## Likely questions, and short answers

| Question | Answer |
|---|---|
| *How do you know the matrix is right?* | Three levels of testing. Every formula is checked against an independent calculation (92 automated tests). On simulations with known truth the errors are correctly sized (pulls ~ N(0,1)) and the true Ωm is recovered. On real Pantheon+ data the published result is reproduced (Ωm 0.332 vs 0.334). |
| *What if our telescope uses a format you didn't list?* | Most tables are read generically, and column names can be mapped by hand in the app or the config. A new reader is a small addition to `readers.py`. |
| *Where do α, β, M come from?* | α and β are fitted from the uploaded data (levels A and B, 20 or more supernovae); the Pantheon+ values in the sidebar are only starting values. M is fitted with the calibrators. |
| *What do the systematics assume?* | Each systematic is a 1σ shift whose effect on every distance is recorded (the Δμ Δμᵀ method used by JLA and Pantheon+). Their sizes are in the config, and they should be set from our instrument's calibration. |
| *Why the "consistency check"?* | It's a goodness-of-fit test of the matrix, not a cosmology result. It caught real bugs during development (χ²/dof = 1.7 exposed a problem in the Pantheon+ covariances). |
| *Can it run without the web page?* | Yes. `sncov build files… -o results` on the command line, or `sncov.run([...])` in Python, for pipelines and clusters. |
| *Is it reproducible?* | Every run saves `config_used.yaml`, and rerunning with it gives an identical matrix (this is tested). `provenance.json` records the SHA-256 of every input and every library version. |

## If something goes wrong

| Problem | Fix |
|---|---|
| Browser shows "This site can't be reached" | The black window was closed. Double-click the `.bat` file again. |
| "Port 8501 is already in use" | An old copy is still running. Close all black windows (or restart the PC) and start again. |
| Light-curve fit fails with a download error | The first SALT3 use needs internet. Do the rehearsal the day before so it's cached. |
| Page looks stuck | Wait for the progress bar (the merge takes ~40 s); otherwise press F5 and repeat the step. |
| Anything else | Open the backup `demo\backup_report.html`. |
