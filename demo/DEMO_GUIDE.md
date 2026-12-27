# Demo guide: SN Covariance Toolkit

A click-by-click script for a demonstration. All scenarios together take about **20 minutes**; with little time, show
Scenario S only (5 minutes). Each step has **what to click** and **what to say**.

The slides are in [docs/sncov_presentation.pdf](../docs/sncov_presentation.pdf), what to say with them in
[docs/sncov_presentation_notes.pdf](../docs/sncov_presentation_notes.pdf), and every calculation behind them in
[docs/sncov_cell_by_cell.pdf](../docs/sncov_cell_by_cell.pdf).

---

## Before the meeting (5 minutes, the day before)

1. Double-click **`F:\CMG\Start_SN_Covariance_App.bat`**. A black window opens and your browser
   goes to **http://localhost:8501**.
   - Keep the black window open. Closing it stops the app.
   - If the browser doesn't open by itself, type `localhost:8501` in the address bar.
2. Run through Scenarios 1–4 below once. This also downloads and caches the SALT3 model for
   offline use.
3. Open the folder **`F:\CMG\demo`** in File Explorer. You'll drag files from here into the browser.
4. During the demonstration, maximise the browser and zoom to about 110% (Ctrl +) so people can read it.
5. Optional backup: open `F:\CMG\demo\backup_report.html` in a second tab in case the
   network or app has a problem.

| Demo file | Data level | What it shows |
|---|---|---|
| `A_raw_lightcurves.csv` | **A**, raw photometry | 8 supernovae, 3 filters; column names `mjd` / `filter` are recognised automatically |
| `A_raw_lightcurves_SNANA.zip` | **A**, SNANA format | the same data as a zip of SNANA `.DAT` files |
| `B_salt_parameters.FITRES` | **B**, SALT fit results | 405 rows, 3 surveys + follow-up duplicates (SNANA FITRES format) |
| `C_distances_no_header.txt` | **C**, distances | 400 supernovae, **no header line**, like the Union2.1 file |
| `E_survey_lightcurves.csv` | **A**, raw photometry | 110 supernovae, a whole small survey: **from raw light curves to both matrices**, with α and β fitted |
| `F_new_telescope_lightcurves.csv`, `F_filter_curves.csv` | **A**, raw photometry | 8 supernovae seen through invented filters, and the curves of those filters: upload the second file under **Your telescope's filter curves** |
| `survey_config.yaml` | config | per-survey intrinsic scatter and calibration, plus an extra β systematic |
| `D_merge_with_pantheon\` | real data | the published Pantheon+ table and its 1701×1701 matrix |

> To switch between scenarios, press **F5** (refresh). That gives a clean session.

---

## Opening (1 minute)

Show the start page.

> "This follows the analysis step by step: light curves, their parameters m_B, x1 and c, the first
> covariance matrix, the distances, and the covariance matrix of the distances. The same
> engine also runs from the command line and from Python."

Point at the five cards. The settings are in the side panel (**»** at the top left).

---

## Scenario 1: raw light curves, level A (3 minutes)

1. Drag **`A_raw_lightcurves.csv`** into the **Raw light curves** box.
2. Under **Your files**, click the line *"A_raw_lightcurves.csv … raw light curves · 8 light curves"*.

> "It recognised by itself that this is raw photometry. The file calls its columns `mjd` and
> `filter`, which were mapped to time and band. If a name isn't recognised, I can choose it from
> these drop-downs. Below is each supernova: 54 points in three filters, plus its redshift."

3. Click **Build covariance matrix**. A progress bar shows *"fitting LC003 (3/8)…"*.

> "For raw data it first fits the standard SALT3 supernova model to every light curve. That gives
> peak brightness, stretch and colour, together with their uncertainties and correlations. Then it
> builds the matrix."

4. When the green message appears, open **2 · m_B, x1, c**: a light curve with its fit, and the numbers it gives.
5. Open **Checks**: 8 supernovae, **Matrix 2 passed ✓**. The consistency check says *"Only 8 SNe: Ωm cannot be
   constrained, held at 0.3; χ²/dof still tests the error sizes"*.

> "With only 8 nearby supernovae you can't measure Ωm, and the tool says so rather than printing a
> meaningless number. χ²/dof is still a valid test that the error bars have the right size."

*(Optional: show `A_raw_lightcurves_SNANA.zip`. The same 8 supernovae as SNANA files inside a zip
give the same result.)*

---

## Scenario S: a whole survey from raw light curves (5 minutes)

A blind test. The file was simulated with **α = 0.165, β = 2.90**. The tool starts from other values (0.148 and 3.112), so a
correct answer can only come from the data.

1. **F5**. Drop **`E_survey_lightcurves.csv`** into the **Raw light curves** box.
2. **Build covariance matrix**. It takes one to two minutes, because 110 light curves are fitted. Use the time to explain the five cards.
3. Go through the steps:

| Tab | Point at | Say |
|---|---|---|
| 2 · m_B, x1, c | the light curve and its fit | "Each light curve gives a peak brightness, a stretch and a colour, with errors." |
| 3 · Matrix 1 | the 3 × 3 blocks, then **Each supernova's own matrix** (choose one, download it) | "The light-curve parameter covariance matrix. No α, β or distance is in it yet." |
| 4 · Distances | α and β, then the worked example | "Matrix 1 is used to find α and β: 0.167 ± 0.012 and 3.25 ± 0.17. The true values are 0.165 and 2.90, so β is about two error bars high. They give the distances." |
| 5 · Matrix 2 | the heatmap | "The distance modulus covariance matrix, 110 × 110: the errors of the distances. This is the result." |

4. Under **α and β** on the first page, change the starting values to 0.10 and 2.5 and build again: the matrix stays the same.
5. Optional, the second method: choose **Direct (the distance straight from the light curve)** on the first page and build again.
   This method needs no α and β and has no Matrix 1. Page 4 then compares the distances of both methods.

---

## Scenario 2: SALT parameters, level B (4 minutes): the main demo

1. Press **F5**. Open the settings with the **»** arrow at the top left.
2. Under **Load a YAML config**, drop **`survey_config.yaml`**. A green
   *"config loaded"* appears.

> "This configuration gives each survey its own intrinsic scatter and calibration uncertainty, and
> adds an uncertainty on β. Every setting is saved with the results, so the matrix can always be
> reproduced."

3. Drag **`B_salt_parameters.FITRES`** into **No raw light curves? Start from a later step**. It's detected as *"SNANA FITRES · light-curve parameters · 405 rows"*.
4. Click **Build covariance matrix**. The green message shows how long it took. **Checks** shows the breakdown under *Where the time went*.

Go through the tabs:

| Where | Point at | Say |
|---|---|---|
| Checks, tiles | 401 SNe, 4 removed, Validation passed, condition number | "4 failed the standard quality cuts; they're listed with reasons. The matrix is symmetric and positive definite, so it can be inverted for a likelihood." |
| 5 · Matrix 2, heatmap | Matrix drop-down → **sys: calibration** | "Each survey forms a block, because supernovae from one telescope share its calibration error. That's what the off-diagonal terms are." |
| 4 · Distances, Hubble diagram | colours per survey | "Distance against redshift with error bars. The line is the best fit." |
| Checks, consistency check | χ²/dof ≈ 0.9 ✓, Ωm ≈ 0.33 ✓ | "This tests the matrix. If the errors are right, χ²/dof is about 1, and it is." |
| 5 · Matrix 2, **Read the numbers** | see below | |
| 5 · Matrix 2, error budget | bar chart | "Blue is statistical, orange is systematic. Here the light-curve measurement errors and intrinsic scatter dominate." |
| 5 · Matrix 2, systematics table | applied ✓ / skipped | "Systematics whose data are missing are skipped and reported, never guessed." |
| Checks, duplicate supernovae (5) | expander | "Five supernovae were observed twice. Their shared errors are correlated automatically." |

**Read the numbers (the 10×10 viewer):**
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

**Optional, the Union3 test (2087 SNe):** load `external\union3\union3_config.yaml` in the settings (it ticks **Fit σ_int per sample**) and upload `external\union3\union3_salt.csv`. It takes one to two minutes. The result shows χ²/dof ≈ 1.04 and Ωm ≈ 0.349, against UNITY's 0.356, plus the fitted scatter of all 25 samples.

## Scenario 3: distances with no header, level C (1 minute)

1. **F5**, then drag **`C_distances_no_header.txt`** into **No raw light curves? Start from a later step**.

> "This file has no column names at all, like the Union2.1 release. It's recognised from its
> layout: name, redshift, distance, error."

2. **Build** → **Checks**: 400 SNe, passed, χ²/dof ≈ 1.05 ✓.

---

## Scenario 4: merge with real Pantheon+ data (4 minutes)

1. **F5**. Drag **`B_salt_parameters.FITRES`** into **No raw light curves? Start from a later step**.
2. Open **Combine with a published sample**:
   - *published table* ← `D_merge_with_pantheon\Pantheon+SH0ES.dat`
   - *published matrix* ← `D_merge_with_pantheon\Pantheon+SH0ES_STAT+SYS.cov` (33 MB, takes a few seconds to upload)
3. **Build** (one to two minutes, mostly reading and checking the 33 MB Pantheon+ matrix). Use the time to talk:

> "This is the real Pantheon+ release: 1701 light curves and its published 1701 by 1701 matrix.
> New supernovae are added, and the links between the two samples come from the systematics they
> share: the redshift system, the dust maps, and so on."

4. **5 · Matrix 2** → scroll to **Merged with published sample**: *1701 base + 401 new → 2102×2102,
   PASSED*.

> "I also validated the tool on Pantheon+ itself. With the published data it selects the same 1590
> supernovae as their paper and gets Ωm = 0.332 ± 0.018. They published 0.334 ± 0.018."

---

## Close: Downloads (1 minute)

Click **Downloads** → **Download everything (zip, …)**. Each button shows its file size.

> "Everything comes out in standard formats: the Pantheon-style .cov, NumPy, FITS and CSV, with
> each component separately. There's also a Hubble table, the error budget, validation and
> provenance files (input checksums and software versions), the exact configuration, and an HTML
> report with all the figures."

---

## Likely questions, and short answers

| Question | Answer |
|---|---|
| *How do you know the matrix is right?* | Three levels of testing. Every formula is checked against an independent calculation. In 100,000 simulated surveys the errors that really occur are those of the matrix (variance ratio 0.9995). For the real surveys Union3 and JLA a separate calculation gives the same matrix, cell by cell, and the published matrix of Pantheon+ agrees to 1.5 % in the size of the errors. Details: `docs/VERIFICATION.md`. |
| *What if our telescope uses a format you didn't list?* | Most tables are read generically, and column names can be mapped by hand in the app or the config. A new reader is a small addition to `readers.py`. |
| *Where do α, β, M come from?* | α and β are fitted from the uploaded data (levels A and B, 20 or more supernovae); the Pantheon+ values on the first page are only starting values. M only shifts all distances together and does not change the matrix. |
| *What do the systematics assume?* | Each systematic is a 1σ shift whose effect on every distance is recorded (the Δμ Δμᵀ method used by JLA and Pantheon+). Their sizes are in the config, and they must be set from our instrument's calibration before the matrix is used for science. |
| *Why the "consistency check"?* | It's a goodness-of-fit test of the matrix, not a cosmology result: with errors of the wrong size χ²/dof moves away from 1. |
| *Does the tool give the Hubble constant?* | No. It ends at the covariance matrix of the distances. The Hubble constant and other properties of the universe are the next step, done with the exported files. |
| *Do errors of α and β go into the matrix?* | Published values: yes, enter their errors. Values fitted to the same supernovae: no. 150 simulated surveys show that adding them would count the same errors twice. |
| *Which method for our telescope?* | SALT for all redshifts. The direct method (MLCS2k2) is a second way for nearby supernovae, z < 0.15. |
| *Can it run without the web page?* | Yes. `sncov build files… -o results` on the command line, or `sncov.run([...])` in Python, for pipelines and clusters. |
| *Is it reproducible?* | Every run saves `config_used.yaml`, and rerunning with it gives an identical matrix (this is tested). `provenance.json` records the SHA-256 of every input and every library version. |

## If something goes wrong

| Problem | Fix |
|---|---|
| Browser shows "This site can't be reached" | The black window was closed. Double-click the `.bat` file again. |
| "Port 8501 is already in use" | An old copy is still running. Close all black windows (or restart the PC) and start again. |
| Light-curve fit fails with a download error | The first SALT3 use needs internet. Do the rehearsal the day before so it's cached. |
| Page looks stuck | Wait for the progress bar (the merge takes up to two minutes); otherwise press F5 and repeat the step. |
| Anything else | Open the backup `demo\backup_report.html`. |
