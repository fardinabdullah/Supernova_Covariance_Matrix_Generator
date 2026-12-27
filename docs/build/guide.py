"""Build docs/sncov_visual_guide.pdf: an illustrated, step-by-step explanation of sncov for readers
without a physics background. Every number is computed by running sncov (see facts.py)."""

from __future__ import annotations

import math
from pathlib import Path

import facts
import figures
import numpy as np
from lib import Book, Doc, S, glyph_check, make_toc
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import NextPageTemplate, PageBreak, Paragraph, Spacer

HERE = Path(__file__).resolve().parent
IMG = HERE / "img"
C_KMS = 299792.458


def g(x, n=4):
    """Fixed decimals, with a true minus sign."""
    return f"{x:.{n}f}".replace("-", "−")


def e(x, n=2):
    """Scientific notation as a × 10^{k}."""
    if x == 0:
        return "0"
    k = int(math.floor(math.log10(abs(x))))
    m = x / 10**k
    return f"{m:.{n}f} × 10^{{{k}}}".replace("-", "−")


def build(out: Path):
    F = facts.collect()
    P = figures.make_all(F)
    f, A, B, Cc, toy = F["four"], F["A"], F["B"], F["C"], F["toy"]
    t = f["t"]
    al, be, M = f["alpha"], f["beta"], f["M"]
    names = f["names"]
    sv = [f["survey_names"].get(s, s) for s in f["surveys"]]
    b = Book(flow=True)

    # ================================================================== cover
    ct = ParagraphStyle("ct", parent=S["part"], fontSize=32, leading=38)
    b.story += [
        Spacer(1, 4.2 * cm),
        Paragraph("sncov, explained", ct),
        Spacer(1, 8),
        Paragraph(
            "A visual, step-by-step guide to how supernova data become distances and a covariance "
            "matrix, for readers without a physics background",
            S["partsub"],
        ),
        Spacer(1, 1.4 * cm),
    ]
    b.p(
        "This guide follows real numbers through the tool. Every value printed here was produced by running "
        "sncov itself while this PDF was being built, so the text and the software cannot disagree."
    )
    b.box(
        "key",
        [
            "- **Part I** — the big picture: what problem the tool solves and the route data take.",
            "- **Part II** — Level A: raw light curves and how the tool turns them into three numbers.",
            "- **Part III** — Level B and Level C: from those numbers (or from finished distances) to a distance.",
            "- **Part IV** — building the covariance matrix by hand for four real supernovae.",
            "- **Part V** — the checks: validation and the consistency check, with every calculation.",
            "- **Part VI** — the app, step by step, and what to say about each screen.",
            "- **Part VII** — results on real published data, questions and answers, glossary.",
        ],
        "how this guide is organised",
    )
    b.p(
        "Each idea comes in small chunks: a plain explanation, an **analogy**, a **worked example** with real "
        "numbers, and sometimes a **check yourself** question. You can read one chunk a day."
    )
    b.story += [NextPageTemplate("main"), PageBreak(), Paragraph("Contents", S["h1"]), make_toc()]

    # ================================================================== PART I
    b.part(
        "The big picture",
        "What the tool is for and where the data go",
        [
            "Before any formula, we need three ideas: a supernova is a lamp of known power, brightness tells "
            "distance, and every measurement has an error that may be shared with other measurements."
        ],
    )

    b.chapter("Why measure supernovae at all?")
    b.h2("A lamp of known power")
    b.p(
        "A Type Ia supernova is the explosion of a white dwarf star. They all explode in almost the same way, so "
        "at their peak they all give out almost the same amount of light. Astronomers call such objects "
        "**standard candles**."
    )
    b.box(
        "analogy",
        [
            "Imagine many identical 100-watt bulbs placed along a dark road. You cannot measure the "
            "distance to each bulb with a tape, but you can measure how bright each one looks. A bulb "
            "that looks four times fainter is twice as far away. Supernovae are those bulbs, scattered "
            "across the universe."
        ],
    )
    b.fig(
        P["candle"],
        13.5,
        "Brightness falls with the square of the distance. Measuring how faint a known lamp "
        "looks tells how far away it is.",
    )
    b.h2("Magnitudes and the distance modulus μ")
    b.p(
        "Astronomers measure brightness in **magnitudes**: a larger magnitude means fainter. The difference "
        "between how bright a supernova looks (m) and how bright it really is (M, its absolute magnitude) is the "
        "**distance modulus μ** (the Greek letter mu):"
    )
    b.eq("μ = m − M = 5 · log_{10}(d / 10 parsec)")
    mu0 = float(t["mu"][0])
    d_pc = 10 ** (mu0 / 5 + 1)
    b.box(
        "example",
        [
            f"Our first real supernova, **{names[0]}**, has μ = {g(mu0)}.",
            f"- Step 1: divide by 5 → {g(mu0 / 5)}.",
            f"- Step 2: add 1 → {g(mu0 / 5 + 1)}.",
            f"- Step 3: 10 to that power → d = {e(d_pc)} parsec = **{d_pc / 1e6:.0f} million parsec** "
            f"(about {d_pc * 3.2616 / 1e6:.0f} million light years).",
            "So μ is just a compact way of writing a distance.",
        ],
    )
    b.h2("What an error in μ means")
    b.p(
        "Every μ has an uncertainty, written σμ (sigma mu), in magnitudes. Because μ uses a logarithm, an error "
        "of δμ magnitudes is a percentage error in distance:"
    )
    b.eq("fractional distance error ≈ (ln 10 / 5) · σμ ≈ 0.46 · σμ")
    b.box(
        "example",
        [
            "- σμ = 0.15 mag → 0.46 × 0.15 = 0.069 → the distance is known to about **7 %**.",
            "- σμ = 0.10 mag → about 4.6 %.",
        ],
    )
    b.h2("Why a matrix, not just a list of errors?")
    b.p(
        "Some errors belong to one supernova only (its own measurement noise). Others are **shared**: if a "
        "telescope's brightness scale is off by 1 %, every supernova that telescope observed is off in the same "
        "direction. A list of errors cannot say that two supernovae move together. A **covariance matrix** can."
    )
    b.box(
        "analogy",
        [
            "Ten students weigh themselves on the same bathroom scale. Each reading has a little random "
            "wobble (own error), but if the scale itself reads 1 kg too heavy, all ten readings are too "
            "heavy together (shared error). Averaging more students removes the wobble but never the "
            "scale's offset. The covariance matrix records both kinds."
        ],
    )
    b.p(
        "For N supernovae the matrix C is an N × N table. The number in row i, column i (the **diagonal**) is "
        "supernova i's total error squared. The number in row i, column j (**off-diagonal**) is how much error "
        "supernovae i and j share. This is the main output of sncov, together with the list of μ."
    )

    b.chapter("The journey of the data")
    b.p("sncov accepts supernova data at three **levels**, depending on how much work has already been done:")
    b.table(
        [
            ["Level", "What you give the tool", "Analogy"],
            [
                "A",
                "raw light curves: brightness measured night after night, in several colour filters",
                "raw video of the lamp",
            ],
            [
                "B",
                "three summary numbers per supernova from a light-curve fit: m_B, x1, c (and their errors)",
                "the lamp's measured brightness, size and colour",
            ],
            ["C", "finished distances μ and their errors", "the final distance, already worked out"],
        ],
        [1, 6, 3.5],
    )
    b.fig(
        P["flow"],
        16,
        "The route through the tool. All three levels end in the same place: a distance per "
        "supernova and one covariance matrix, which is then validated and checked.",
    )
    b.table(
        [
            ["Stage", "What happens", "Chapter"],
            ["Read", "open each file, recognise the format and columns, decide the level", "3, 8"],
            ["Light-curve fit (A)", "fit the SALT model to each light curve", "4"],
            ["Quality cuts", "remove supernovae with unreliable measurements", "5"],
            ["Distances", "Tripp relation turns m_B, x1, c into μ", "6"],
            ["Statistical errors", "each supernova's own errors → diagonal", "10"],
            ["Systematic errors", "shared errors → whole matrix", "11"],
            ["Validation", "five mathematical checks, repair if needed", "13"],
            ["Consistency check", "does the matrix describe the scatter honestly?", "14"],
            ["Export", "matrix files, tables, figures, report, provenance", "16"],
        ],
        [3, 7, 1.4],
    )

    # ================================================================== PART II
    b.part(
        "Level A: raw light curves",
        "From brightness measured night by night to three numbers",
        [
            "Level A is the most raw input. Here the tool does the most work: it fits a model of a supernova "
            "explosion to the measurements."
        ],
    )

    b.chapter("What a light curve is")
    raw = A["raw"]
    n_lc = raw["name"].nunique()
    per = int(raw.groupby("name").size().iloc[0])
    b.p(
        f"A **light curve** is a list of brightness measurements of one supernova over time. The demo file "
        f"`demo/A_raw_lightcurves.csv` contains {n_lc} supernovae, each with {per} measurements in three "
        f"filters (g, r, i: green, red and near-infrared light). These are its first rows:"
    )
    rows = [["name", "z", "mwebv", "mjd", "filter", "flux", "fluxerr", "zp", "zpsys"]]
    for _, r in raw.head(4).iterrows():
        rows.append(
            [
                r["name"],
                f"{r['z']:.5f}",
                f"{r['mwebv']}",
                f"{r['mjd']:.3f}",
                r["filter"],
                f"{r['flux']:.1f}",
                f"{r['fluxerr']:.1f}",
                f"{r['zp']}",
                r["zpsys"],
            ]
        )
    b.table(rows, [1.2, 1.3, 1.0, 1.7, 1.1, 1.3, 1.3, 0.7, 0.9], size=8.8)
    b.table(
        [
            ["Column", "Plain meaning"],
            ["name", "which supernova"],
            ["z", "redshift: how much the light was stretched on its way; a proxy for distance (bigger z → farther)"],
            ["mwebv", "dust of our own Milky Way in front of the supernova; 0 here, because the demo has none"],
            ["mjd", "date of the measurement (Modified Julian Date: days counted from 17 November 1858)"],
            ["filter", "which colour of light was measured"],
            ["flux, fluxerr", "the brightness measured and its uncertainty, in counts"],
            ["zp, zpsys", "zero point and magnitude system: the ruler that converts counts into magnitudes"],
        ],
        [1.6, 7],
    )
    b.fig(
        P["lightcurve"],
        15.5,
        f"Demo supernova {A['fits']['name'][0]}: it brightens for about two weeks, then "
        "fades. Dots are measurements, lines the model the tool fitted.",
    )
    b.box(
        "analogy",
        [
            "A light curve is like recording a firework's brightness with three coloured cameras. "
            "The fit finds the one 'standard firework' recipe that best matches all three recordings."
        ],
    )

    b.chapter("The SALT fit: turning a light curve into numbers")
    b.p(
        "The tool compares each light curve with **SALT3**, a model of how a typical Type Ia supernova looks over "
        "time and colour. The model has four knobs:"
    )
    b.table(
        [
            ["Knob", "Meaning", "Analogy"],
            ["t0", "date of peak brightness", "when the firework is brightest"],
            ["x0", "overall brightness scale (gives m_B)", "how bright it looks to us"],
            ["x1", "stretch: how slowly it rises and fades", "a long, slow firework vs a quick one"],
            ["c", "colour: how red it looks", "seen through dusty glass"],
        ],
        [1, 4, 4],
    )
    b.fig(
        P["stretch"],
        15.5,
        "Left: a larger x1 means a broader light curve. Right: a redder supernova (c > 0) "
        "looks dimmer. Both effects are corrected later (chapter 6).",
    )
    b.h2("How the knobs are found")
    b.nl(
        [
            "Pick values for t0, x0, x1, c.",
            "Predict the flux for every measured point.",
            "For each point, compute (measured − predicted) ÷ error, and square it.",
            "Add them all up. This sum is the fit's χ² (chi-square).",
            "Change the knobs to make χ² as small as possible (the minimiser iminuit does this).",
        ]
    )
    f0 = A["fits"].iloc[0]
    b.p(
        f"For {f0['name']} the best knobs give χ² = {f0['chi2']:.1f} for {int(f0['ndof'])} degrees of freedom: a "
        f"good fit (χ² should be near the number of points minus the number of knobs). The **fit probability** "
        f"{f0['fitprob']:.4f} says how likely such a χ² is if the model is right; the quality cut needs > 0.001."
    )
    b.h2("From x0 to m_B")
    mbc = -2.5 * math.log10(f0["x0"]) + 10.635
    b.eq("m_B = −2.5 · log_{10}(x0) + 10.635")
    b.box(
        "example",
        [
            f"- x0 = {f0['x0']:.7f}",
            f"- log_{{10}}(x0) = {math.log10(f0['x0']):.5f}",
            f"- −2.5 × that = {-2.5 * math.log10(f0['x0']):.5f}",
            f"- + 10.635 = **m_B = {mbc:.4f}** (the tool reports {f0['mb']:.4f})",
        ],
    )
    b.box(
        "code",
        [
            "The tool reports x0 on the SNANA magnitude scale used by Pantheon+ and DES: it multiplies "
            "sncosmo's x0 by 10^{0.4 × 0.27} (setting `snana_mag_offset`, 0 for the JLA scale). That is "
            "why the figure above divides x0 by this factor before drawing the model."
        ],
    )
    b.h2("All eight demo fits")
    rows = [["SN", "z", "x1 ± err", "c ± err", "m_B ± err", "χ² / dof", "fit prob."]]
    for _, r in A["fits"].iterrows():
        rows.append(
            [
                r["name"],
                f"{r['z']:.4f}",
                f"{g(r['x1'], 3)} ± {r['x1_err']:.3f}",
                f"{g(r['c'], 3)} ± {r['c_err']:.3f}",
                f"{r['mb']:.3f} ± {r['mb_err']:.3f}",
                f"{r['chi2']:.1f} / {int(r['ndof'])}",
                f"{r['fitprob']:.3f}",
            ]
        )
    b.table(rows, [1.1, 1.1, 1.9, 1.9, 2.1, 1.5, 1.2], size=8.8)
    b.p(
        "Each fit also gives the 3 × 3 covariance of (m_B, x1, c): how their errors are linked. These numbers are "
        "exactly a Level B row, so from here on Level A and Level B follow the same path."
    )

    b.chapter("Quality cuts")
    b.p(
        "Not every measurement is trustworthy. Before computing distances the tool removes supernovae whose "
        "numbers fall outside the range where the standard-candle method is known to work:"
    )
    b.table(
        [
            ["Cut (default)", "Why"],
            ["|x1| < 3", "extremely stretched supernovae are unusual and poorly modelled"],
            ["−0.3 < c < 0.3", "very red or very blue ones are outside the calibrated colour range"],
            ["σ_x1 < 1.5", "the stretch was not measured well"],
            ["σ of the peak date < 2 days", "the peak was not observed well"],
            ["fit probability > 0.001", "the model did not fit the light curve"],
            ["z ≥ z_min", "very nearby supernovae are dominated by galaxy motions"],
            ["a valid error", "rows without a usable uncertainty cannot be used"],
        ],
        [3, 7],
    )
    rm = B["removed"]
    b.box(
        "example",
        [f"The demo Level B file has 405 rows. The cuts removed {len(rm)}:"]
        + [f"- {r['name']}: {r['reason']}" for _, r in rm.iterrows()]
        + [
            f"leaving **{len(B['t'])}** supernovae. The app lists them under *Removed by quality cuts* and the "
            "downloads include `removed_by_cuts.csv`."
        ],
    )
    b.box(
        "analogy",
        [
            "A teacher marking an exam ignores the answer sheets that are unreadable. It is not about "
            "the student's score; the sheet simply cannot be graded reliably."
        ],
    )

    # ================================================================== PART III
    b.part(
        "Level B and Level C",
        "From three numbers, or from finished distances, to μ",
        [
            "Level B gives the tool m_B, x1 and c for every supernova. The Tripp relation turns them into a "
            "distance. Level C skips this step because the distance is already given."
        ],
    )

    b.chapter("The Tripp relation: a distance from three numbers")
    b.p(
        "Supernovae are almost, but not exactly, identical. Slower ones (large x1) are a bit brighter; redder "
        "ones (large c) look dimmer because of dust. The **Tripp relation** corrects for both:"
    )
    b.eq(
        "μ = m_B − M + α·x1 − β·c + δ_host − δ_bias",
        f"defaults: α = {al}, β = {be}, M = {M} (Pantheon+); δ_host is the host-galaxy step (γ = 0 by default); "
        "δ_bias is a bias correction supplied with the data",
    )
    r0 = t.iloc[0]
    bias0 = float(r0.get("biascor", 0.0))
    b.box(
        "example",
        [
            f"Real supernova **{names[0]}** (from the Pantheon+ release, {sv[0]} survey, z = {r0['z']:.5f}):",
            f"- measured m_B = {r0['mb']:.4f}, x1 = {g(r0['x1'], 6)}, c = {g(r0['c'], 6)}, bias correction = {bias0}",
            f"- m_B − M = {r0['mb']:.4f} + {-M} = {r0['mb'] - M:.4f}",
            f"- + α·x1 = {al} × {g(r0['x1'], 6)} = {g(al * r0['x1'], 4)}",
            f"- − β·c = −{be} × ({g(r0['c'], 6)}) = {g(-be * r0['c'], 4)}",
            f"- − δ_bias = {g(-bias0, 4)}",
            f"- total: **μ = {g(r0['mu'], 4)}**, the value the tool computed",
        ],
    )
    b.fig(
        P["tripp"],
        15.5,
        "The same calculation as a picture. Most of μ comes from m_B − M; the corrections "
        "are a few hundredths of a magnitude, but they matter for precision.",
    )
    b.box(
        "analogy",
        [
            "Judging a runner's speed from a race time: you correct for a headwind (colour/dust) and "
            "for the runner's stride (stretch). The corrected time is fair to compare between runners."
        ],
    )

    b.chapter("The light-curve error of one supernova")
    b.p(
        "m_B, x1 and c each have an error, and the fit tells how those errors are linked (covariances C). Because "
        "μ adds α·x1 and subtracts β·c, the error of μ from the light curve is:"
    )
    b.eq("σ²_lc = σ²_mB + α²σ²_x1 + β²σ²_c + 2α·C(m_B,x1) − 2β·C(m_B,c) − 2αβ·C(x1,c)")
    terms = [
        ("σ²_mB", r0["mb_err"] ** 2, f"{r0['mb_err']:.6f}²"),
        ("α²σ²_x1", al**2 * r0["x1_err"] ** 2, f"{al}² × {r0['x1_err']:.5f}²"),
        ("β²σ²_c", be**2 * r0["c_err"] ** 2, f"{be}² × {r0['c_err']:.6f}²"),
        ("+2α·C(m_B,x1)", 2 * al * r0["cov_mb_x1"], f"2 × {al} × {r0['cov_mb_x1']:.6f}"),
        ("−2β·C(m_B,c)", -2 * be * r0["cov_mb_c"], f"−2 × {be} × {r0['cov_mb_c']:.6f}"),
        ("−2αβ·C(x1,c)", -2 * al * be * r0["cov_x1_c"], f"−2 × {al} × {be} × {r0['cov_x1_c']:.6f}"),
    ]
    rows = [["Term", "Calculation", "Value (mag²)"]] + [[n, c_, g(v, 6)] for n, v, c_ in terms]
    tot = sum(v for _, v, _ in terms)
    rows.append(["**σ²_lc**", "sum", f"**{g(tot, 6)}**"])
    b.table(rows, [2.2, 4.5, 2])
    b.p(
        f"So the light-curve error alone is √{tot:.6f} = {math.sqrt(tot):.4f} mag. The tool's value is "
        f"{f['stat']['light_curve'][0]:.6f} mag²: the same."
    )
    b.box(
        "key",
        [
            "A positive link between m_B and c, multiplied by −2β, reduces the error: when the fit "
            "over-estimates the brightness it also tends to over-estimate the redness, and the Tripp "
            "relation subtracts the redness, so the two mistakes partly cancel."
        ],
    )
    b.fig(
        P["lc_terms"],
        12,
        "Linked errors can add (green) or cancel (red). Ignoring the links would give the wrong error.",
    )

    b.chapter("Level C: when distances are already given")
    vc = Cc["val"]
    b.p(
        "At Level C the file already contains μ and σμ for every supernova, so there is no fit and no Tripp "
        "relation. The tool uses μ as given and takes σμ² as the full statistical error (the diagonal). "
        "Systematics that need other columns (for example x1, c) are listed as *skipped*, with the reason."
    )
    b.p(
        "A Level C file may come with its own published N × N matrix. Uploaded with the data, a matrix of "
        "matching size is recognised automatically:"
    )
    b.table(
        [
            ["Matrix size", "Interpretation (auto)"],
            ["N × N with Level C data", "the total covariance: used as it is"],
            ["N × N with Level B data", "a systematic covariance: added to the statistical part"],
            ["3N × 3N", "the covariance of all m_B, x1, c (JLA style): converted with A·C·Aᵀ"],
            ["any other size", "ignored, with a note"],
        ],
        [3, 6],
    )
    b.box(
        "example",
        [
            f"`demo/C_distances_no_header.txt` has no header line; the tool recognises the columns from "
            f"their values. Result: {len(Cc['t'])} supernovae, validation "
            f"{'passed' if vc.passed else 'failed'}, condition number {vc.condition_number:.1f}, "
            f"consistency check: {Cc['fit'].summary().split(': ', 1)[1]}."
        ],
    )
    b.p(
        "Level C also supports **merging**: a published sample and its matrix are kept as they are, and the new "
        "supernovae are added as a new block. The cross block X holds the shared systematics between old and "
        "new supernovae."
    )
    b.fig(P["merge"], 5.6, "Merging a published sample with new supernovae into one matrix.")

    # ================================================================== PART IV
    b.part(
        "Building the covariance matrix",
        "Every entry calculated by hand, for four real supernovae",
        [
            "To see every step we take a tiny sample: four real supernovae from the Pantheon+ release. The "
            "matrix is then only 4 × 4, small enough to write out completely."
        ],
    )

    b.chapter("Meet the four supernovae")
    rows = [["SN", "survey", "z", "σ_z", "m_B", "x1", "c", "μ"]]
    for i, r in t.iterrows():
        rows.append(
            [
                names[i],
                sv[i],
                f"{r['z']:.5f}",
                f"{r['zerr']:.5f}",
                f"{r['mb']:.4f}",
                g(r["x1"], 3),
                g(r["c"], 3),
                f"{r['mu']:.4f}",
            ]
        )
    b.table(rows, [1.4, 1, 1.2, 1.1, 1.2, 1, 1, 1.3])
    b.p(
        "Two of them (6057 and 18965) were observed by the same survey, SDSS. Remember that: it will create a "
        "shared error between them."
    )
    b.box(
        "code",
        [
            "The four rows are in `docs/build/data/four_pantheon_plus.csv`. Build their matrix yourself:",
            ("code", "sncov build docs/build/data/four_pantheon_plus.csv -o four_results"),
        ],
    )

    b.chapter("Statistical part: each supernova's own errors")
    b.p(
        "Statistical errors belong to one supernova only, so they go on the diagonal. The tool adds these "
        "pieces (all in mag², i.e. errors squared):"
    )
    b.h3("1. Light curve")
    b.p("Computed in chapter 7 for 370356; the same formula for the others.")
    b.h3("2. Intrinsic scatter σ_int")
    b.p(
        "Even after the Tripp corrections, supernovae are not perfectly identical. The remaining natural "
        "spread is σ_int = 0.10 mag by default, so each supernova gets 0.10² = 0.0100. It can be set per survey "
        "or fitted per sample (the fit chooses σ_int so that χ²/dof = 1 inside each sample)."
    )
    b.box("analogy", ["Even identical bulbs from one factory differ by a few percent. That factory spread is σ_int."])
    b.h3("3. Gravitational lensing (0.055 z)²")
    zz = t["z"].to_numpy(float)
    b.p("Light passing near galaxies is bent and slightly magnified or dimmed. Farther supernovae are affected more:")
    b.table(
        [["SN", "z", "0.055 × z", "squared"]]
        + [[names[i], f"{zz[i]:.5f}", f"{0.055 * zz[i]:.6f}", e((0.055 * zz[i]) ** 2)] for i in range(4)],
        [1.5, 1.5, 2, 2],
    )
    b.h3("4. Redshift error (dμ/dz · σ_z)²")
    d = f["dmudz"]
    b.p(
        "An error in the redshift moves the predicted distance. How much depends on dμ/dz, the slope of μ "
        "against z: steep for nearby supernovae, flat for far ones (close to 2.17/z at low z)."
    )
    b.table(
        [["SN", "dμ/dz", "σ_z", "dμ/dz × σ_z", "squared"]]
        + [
            [
                names[i],
                f"{d[i]:.2f}",
                f"{t['zerr'][i]:.5f}",
                f"{d[i] * t['zerr'][i]:.5f}",
                f"{(d[i] * t['zerr'][i]) ** 2:.7f}",
            ]
            for i in range(4)
        ],
        [1.5, 1.4, 1.4, 1.8, 1.8],
    )
    b.p(
        f"The nearby 370356 has by far the largest redshift error ({f['stat']['redshift_error'][0]:.5f} mag²): "
        "a tiny redshift mistake is a big distance mistake when the object is close."
    )
    b.h3("5. Peculiar velocity — and why it is missing here")
    vz = float(np.median(t["zerr"])) * C_KMS
    b.p(
        "Galaxies move on their own (about 250 km/s), which changes the redshift slightly. Normally the tool "
        f"adds (dμ/dz · (1+z) · 250 / c)². But Pantheon+ redshift errors already include this motion: the median "
        f"σ_z × c is {vz:.0f} km/s, above the 100 km/s threshold. The tool notices this and does not count the "
        "velocity twice. It writes a note saying so."
    )
    b.h3("6. Bias-correction error")
    b.p(
        "When the data provide an uncertainty for the bias correction, its square is added: "
        + ", ".join(f"{names[i]} {f['stat']['bias_correction_error'][i]:.6f}" for i in range(4))
        + "."
    )
    b.h3("Adding it up")
    comp = list(f["stat"].items())
    rows = [["Piece"] + names]
    for k, v in comp:
        rows.append([k.replace("_", " ")] + [f"{x:.7f}" for x in v])
    sd = np.diag(f["C_stat"])
    rows.append(["**total (diagonal of C_stat)**"] + [f"**{x:.7f}**" for x in sd])
    b.table(rows, [3, 1.6, 1.6, 1.6, 1.6], size=9)
    b.fig(
        P["stat_stack"],
        15,
        "The same numbers as stacked bars: the light curve and intrinsic scatter "
        "dominate; the redshift error matters only for the nearest supernova.",
    )

    b.chapter("Systematic part: shared errors")
    b.p(
        "A systematic is one common cause that can push many distances at once. The tool handles every "
        "systematic the same way, in three steps:"
    )
    b.nl(
        [
            "Shift the cause by its 1σ uncertainty (for example: the SDSS brightness scale by 0.01 mag).",
            "Recompute every distance, and write down how much each one moved: a list Δμ with one number per "
            "supernova.",
            "Multiply the list with itself (Δμ Δμᵀ) to get an N × N matrix, and add these matrices for all "
            "systematics.",
        ]
    )
    b.eq("C_sys = Σ_k Δμ_k Δμ_kᵀ   →   entry (i, j) = Σ_k Δμ_k[i] · Δμ_k[j]")
    b.box(
        "analogy",
        [
            "If the bathroom scale is 1 kg heavy, everyone weighed on it is 1 kg heavy. Student i and "
            "student j then share an error of 1 × 1 = 1 kg². Students weighed on a different scale share "
            "nothing with them: 1 × 0 = 0."
        ],
    )
    rows = [["Systematic", "how Δμ is computed"] + names]
    expl = {
        "calibration": "0.01 for the survey's own SNe, 0 otherwise (one list per survey)",
        "redshift_shift": "dμ/dz × 4 × 10^{−5}",
        "mw_extinction": "0.05 × E(B−V) × (R_B − β)",
        "bias_correction": "0.1 × δ_bias",
        "host_mass_step": "γ-shift 0.01 × (S − ½): ±0.005",
    }
    for nm, _, vecs, _ in f["sys"]:
        for k, v in enumerate(vecs):
            lab = nm.replace("_", " ") + (f" ({['PS1', 'SDSS', 'SNLS'][k]})" if nm == "calibration" else "")
            rows.append([lab, expl.get(nm, "") if k == 0 else "″"] + [g(x, 6) for x in v])
    b.table(rows, [2.4, 3.8, 1.3, 1.3, 1.3, 1.3], size=8.6)
    b.fig(
        P["sys_vectors"],
        15.5,
        "Each group of bars is one Δμ list. Calibration shows each supernova's own "
        "survey; the host-mass step pushes low-mass and high-mass hosts in opposite "
        "directions.",
    )
    b.h2("One outer product, step by step")
    v = [vv for nm, _, vecs, _ in f["sys"] if nm == "calibration" for vv in vecs][1]
    b.p("Take the SDSS calibration list Δμ = [" + ", ".join(g(x, 2) for x in v) + "]. Its outer product Δμ Δμᵀ is:")
    outer = np.outer(v, v)
    b.table(
        [[""] + names] + [[names[i]] + [f"{outer[i, j]:.4f}" for j in range(4)] for i in range(4)],
        [1.5, 1.5, 1.5, 1.5, 1.5],
    )
    b.p(
        "Only the two SDSS supernovae (6057 and 18965) receive 0.0001 = 0.01², and they receive it on the "
        "diagonal **and** in their shared cell. That shared 0.0001 is the 'same scale' effect."
    )
    b.h2("Opposite directions give negative entries")
    hv = [vv for nm, _, vecs, _ in f["sys"] if nm == "host_mass_step" for vv in vecs][0]
    b.p(
        f"The host-mass list is [{', '.join(g(x, 3) for x in hv)}]: the first two supernovae sit in low-mass "
        f"galaxies, the last two in high-mass ones. Their shared entry is (−0.005) × (+0.005) = −0.000025: when "
        f"one group moves up, the other moves down."
    )
    b.h2("The systematic matrix")
    cs = f["C_sys"]
    b.table(
        [[""] + names] + [[names[i]] + [e(cs[i, j]) for j in range(4)] for i in range(4)],
        [1.5, 1.8, 1.8, 1.8, 1.8],
        size=9,
    )

    b.chapter("The total matrix, errors and correlations")
    b.eq("C = C_stat + C_sys")
    C = f["C"]
    b.table(
        [[""] + names] + [[names[i]] + [g(C[i, j], 7) for j in range(4)] for i in range(4)],
        [1.5, 1.8, 1.8, 1.8, 1.8],
        size=9.2,
    )
    b.fig(
        P["assembly"],
        16,
        "The total matrix is the sum of the statistical part (diagonal only) and the "
        "systematic part (shared entries, shown × 10^{6}).",
    )
    b.h2("Errors: the square root of the diagonal")
    sig = np.sqrt(np.diag(C))
    b.table(
        [["SN", "C_ii", "σμ = √C_ii", "distance error ≈ 0.46 σμ"]]
        + [[names[i], g(C[i, i], 7), f"{sig[i]:.4f} mag", f"{46.05 * sig[i]:.1f} %"] for i in range(4)],
        [1.5, 2, 2, 2.5],
    )
    b.h2("Correlation: sharing on a scale from −1 to +1")
    b.p(
        "Covariances are hard to compare because they depend on how big each error is. Dividing by both "
        "errors gives the **correlation**:"
    )
    b.eq("ρ_ij = C_ij / (σ_i · σ_j)")
    b.box(
        "example",
        [
            f"6057 and 18965: ρ = {e(C[1, 2])} / ({sig[1]:.4f} × {sig[2]:.4f}) = **{f['corr'][1, 2]:.4f}**",
            "A supernova with itself: ρ = C_ii / (σ_i σ_i) = C_ii / C_ii = 1, always.",
        ],
    )
    b.fig(
        P["corr4"],
        9,
        "Correlation matrix of the four supernovae. Off-diagonal values are small because "
        "own errors (0.13–0.15 mag) are much larger than shared ones (≈ 0.01 mag).",
    )
    b.box(
        "say",
        [
            '"The covariance matrix tells a cosmology fit which errors are independent and which are '
            "shared. Each shared error is small for one supernova, but it does not average away when "
            'thousands of supernovae are combined, so it must be in the matrix."'
        ],
    )
    b.box(
        "key",
        [
            "Supernovae observed more than once (duplicates, for example by two surveys) are kept as "
            "separate rows. Their intrinsic, lensing and velocity errors are physically the same, so the "
            "tool adds them as off-diagonal terms. In the demo Level B file the tool reports: "
            f"*{B['notes'][0]}*."
        ],
    )

    # ================================================================== PART V
    b.part(
        "Checking the result",
        "Validation and the consistency check",
        [
            "A covariance matrix must obey strict mathematical rules, and it should describe the real scatter "
            "of the data. The tool checks both."
        ],
    )

    b.chapter("Validation: five checks")
    b.fig(P["validation_flow"], 16, "The five validation checks, run on every matrix.")
    vr = f["validation"]
    b.table(
        [
            ["Check", "Question", "How the tool tests it", "Our 4 SNe"],
            ["V1 finite", "no blanks, no infinities?", "every entry is a real number", "yes"],
            [
                "V2 symmetric",
                "C_ij = C_ji?",
                "|C_ij − C_ji| / √(C_ii C_jj) ≤ 10^{−5}, then exact average",
                f"yes (max diff {vr.max_asymmetry:g})",
            ],
            ["V3 positive diagonal", "every error² > 0?", "all C_ii > 0", "yes"],
            [
                "V4 positive-definite",
                "is every combination's error² > 0?",
                "smallest eigenvalue > 0",
                f"yes ({vr.min_eigenvalue:.6f})",
            ],
            ["V5 Cholesky", "can C be split as L·Lᵀ?", "numpy.linalg.cholesky succeeds", "yes"],
        ],
        [2, 2.6, 3.8, 2],
    )
    b.p(
        "Two more numbers are reported but do not decide pass/fail: the largest |ρ| (should be ≤ 1) and the "
        "**condition number**, explained at the end of this chapter."
    )
    b.h2("Why positive-definite matters")
    b.p("Any combination of supernovae, for example 'SN1 minus SN2', has an error too. The matrix predicts it:")
    b.eq("error²(a·SN1 + b·SN2) = a²·C_11 + b²·C_22 + 2ab·C_12")
    b.p(
        "An error² can never be negative. A matrix is **positive-definite** when every possible combination "
        "gives a positive error². Here is a 2 × 2 example with C_11 = 0.04 and C_22 = 0.09:"
    )
    b.box(
        "example",
        [
            "Good matrix, shared C_12 = 0.01:",
            "- SN1 − SN2: 0.04 + 0.09 − 2 × 0.01 = **0.11** ✓",
            "Impossible matrix, shared C_12 = 0.07:",
            "- SN1 − SN2: 0.04 + 0.09 − 2 × 0.07 = **−0.01** ✕ a negative error², impossible",
            "The shared part (0.07) cannot be larger than the errors allow: √(0.04 × 0.09) = 0.06.",
        ],
    )
    b.fig(
        P["combos"],
        15.5,
        "Error² of several combinations. In the impossible matrix two combinations come out negative (red).",
    )
    b.box(
        "analogy",
        [
            "Two friends say they share more money than either of them owns. Each statement alone "
            "looks fine; together they are impossible. Validation catches that."
        ],
    )
    b.h2("The Cholesky test, step by step")
    b.p(
        "Checking every combination is impossible, so the tool uses a shortcut: it tries to split C into "
        "independent sources, C = L · Lᵀ (L is a lower-triangular table). This works only if C is "
        "positive-definite; a negative number under a square root means it is not. Example with three "
        "supernovae:"
    )
    b.code("C = | 0.04    0.01    0.02  |\n    | 0.01    0.0925  0.02  |\n    | 0.02    0.02    0.075 |")
    b.nl(
        [
            "L11 = √C11 = √0.04 = 0.2  (SN1 is made of source 1 only)",
            "L21 = C21 / L11 = 0.01 / 0.2 = 0.05  (SN2's share of source 1)",
            "L22 = √(C22 − L21²) = √(0.0925 − 0.0025) = √0.09 = 0.3  (SN2's own new source)",
            "L31 = C31 / L11 = 0.02 / 0.2 = 0.1",
            "L32 = (C32 − L31·L21) / L22 = (0.02 − 0.005) / 0.3 = 0.05",
            "L33 = √(C33 − L31² − L32²) = √(0.075 − 0.01 − 0.0025) = √0.0625 = 0.25",
        ]
    )
    b.fig(
        P["cholesky"],
        14.5,
        "Each supernova's error² split into independent pieces. All pieces are real numbers, so the matrix passes.",
    )
    b.box(
        "warn",
        [
            "If C33 were 0.012 instead, step 6 would need √(0.012 − 0.01 − 0.0025) = √(−0.0005): no "
            "real answer. Cholesky fails, and the matrix is not positive-definite."
        ],
    )
    b.h2("Repair")
    b.p(
        "If a check fails, the tool replaces C with the **nearest valid matrix** (Higham's method): negative "
        "eigenvalues are raised to a tiny positive value (10^{−12} × the largest) and the result is made "
        "symmetric again. The change is reported in the notes, so nothing is hidden. On correctly built input "
        "this never happens."
    )
    b.h2("Condition number")
    b.p(
        "The **eigenvalues** of C are the error² of its independent directions. The ratio of the largest to the "
        "smallest is the condition number:"
    )
    b.eq("condition number = λ_max / λ_min")
    b.box(
        "example",
        [
            f"Our 4 SNe: λ from {vr.min_eigenvalue:.6f} to {vr.max_eigenvalue:.6f} → "
            f"{vr.max_eigenvalue:.6f} / {vr.min_eigenvalue:.6f} = **{vr.condition_number:.3f}**",
            f"Demo Level B (401 SNe): {B['val'].condition_number:.1f}. Union3 (2087): 147. "
            "Pantheon+ (1590): about 3000. All fine: problems start around 10^{12}.",
        ],
    )
    b.fig(
        P["condition"],
        13,
        "Two nearly identical supernovae (correlation close to 1) make the matrix hard to "
        "invert, which shows up as a large condition number.",
    )
    b.box(
        "analogy",
        [
            "Telling two almost identical twins apart from a blurry photo: the smallest difference "
            "decides everything, so small errors in the photo matter a lot. A large condition number "
            "means the matrix has such 'twins'."
        ],
    )

    b.chapter("The consistency check")
    b.p(
        "Validation proves the matrix is mathematically sound. The consistency check asks a different "
        "question: **do the errors in the matrix match the real scatter of the distances?** It is an extra "
        "safety check, not the purpose of the tool."
    )
    b.h2("Step 1: a model line")
    b.p(
        "Cosmology predicts μ for every redshift z. In the standard model (flat ΛCDM) the line depends on Ωm, "
        "the share of the universe's energy in matter:"
    )
    b.eq(
        "μ_model(z) = 5 · log_{10}( d_L(z; Ωm, H0) / 10 pc )",
        "d_L is the luminosity distance; H0 = 70 is fixed, because an offset absorbs it",
    )
    rows = [["z", "μ for Ωm = 0.349"]] + [
        [str(zv), f"{float(m):.3f}"]
        for zv, m in zip(
            (0.01, 0.1, 0.5, 1.0, 2.0),
            facts.distance_modulus(np.array([0.01, 0.1, 0.5, 1.0, 2.0]), None, 70.0, 0.349),
            strict=True,
        )
    ]
    b.table(rows, [1, 2])
    b.fig(
        P["model_lines"],
        15.5,
        "More matter slows the expansion, so far supernovae are closer (lower μ). "
        "Ωm only changes the far end of the line.",
    )
    b.h2("Step 2: residuals and pulls")
    b.p(
        "For each supernova: **residual** = μ (dot) − μ_model (line) − offset dM. The offset dM absorbs the "
        "unknown common zero point. Dividing a residual by its error gives a **pull**: how many errors away the dot is."
    )
    b.fig(
        P["hubble"],
        15.5,
        "Top: the Hubble diagram of the demo Level B data with the fitted line. Bottom: "
        "the residuals scatter around zero.",
    )
    b.h2("Step 3: χ² — one number for the whole fit")
    b.p(
        "With independent errors, χ² is the sum of squared pulls. With a covariance matrix, shared errors are "
        "included through the inverse matrix:"
    )
    b.eq("χ² = rᵀ C^{−1} r", "r is the list of residuals")
    b.p("A small example with three supernovae and independent errors shows the idea:")
    rows = [["Ωm tried", "μ_model at z = 0.1, 0.5, 1.0", "χ²"]]
    for om, (mline, c2) in toy["rows"].items():
        rows.append([str(om), ", ".join(f"{x:.2f}" for x in mline), f"{c2:.2f}"])
    b.table(rows, [1.3, 4, 1.3])
    b.box(
        "example",
        [
            "Data: z = 0.1, 0.5, 1.0; μ = 38.35, 42.20, 44.10; σ = 0.05, 0.04, 0.06.",
            f"For each Ωm, χ² = Σ ((μ − μ_model) / σ)². The smallest χ² is at **Ωm = {toy['best']:.3f}**, "
            f"χ² = {toy['chi2']:.2f}.",
            f"χ² rises by 1 at Ωm = {toy['lo']:.3f} and {toy['hi']:.3f}, so the result is "
            f"Ωm = {toy['best']:.3f} ± {(toy['hi'] - toy['lo']) / 2:.3f}.",
        ],
    )
    b.h2("Step 4: finding the best Ωm")
    fit = B["fit"]
    b.p(
        "The tool does not guess: an optimiser (a Newton method that uses the slope and the curvature of χ²) changes Ωm and dM and "
        "keeps the values with the smallest χ². About five trials are enough. The ± error comes from "
        "the curvature of χ² at the minimum."
    )
    b.fig(
        P["chi2_scan"],
        14,
        f"χ² against Ωm for the demo Level B data. Minimum at Ωm = "
        f"{fit.params['Om0']:.3f}; the shaded band is ± {fit.errors['Om0']:.3f}.",
    )
    b.h2("Step 5: is χ² reasonable?")
    dof = fit.ndof
    tol = max(0.2, 3 * math.sqrt(2 / dof))
    b.p(
        "**Degrees of freedom** (dof) = number of supernovae − number of fitted knobs (2 for ΛCDM: Ωm, dM). If "
        "the errors are honest, χ² ≈ dof, so χ²/dof ≈ 1."
    )
    b.box(
        "example",
        [
            f"Demo Level B: χ² = {fit.chi2:.1f}, dof = {len(B['t'])} − 2 = {dof} → χ²/dof = **{fit.chi2 / dof:.3f}**.",
            f"Accepted range: 1 ± max(0.2, 3·√(2/dof)) = 1 ± {tol:.2f} → ✓.",
            f"Ωm = {fit.params['Om0']:.3f} ± {fit.errors['Om0']:.3f}, inside the expected 0.2–0.45 → ✓.",
        ],
    )
    b.table(
        [
            ["χ²/dof", "Meaning"],
            ["≈ 1", "errors match the scatter"],
            ["much above 1", "errors too small, or a wrong distance or column mapping"],
            ["much below 1", "errors too large, for example a systematic counted twice"],
        ],
        [2, 6],
    )
    b.fig(P["pulls"], 13, "The pulls follow the expected bell curve: about 68 % within ±1 error.")
    b.h2("Special cases and other models")
    b.bl(
        [
            "**Few or nearby supernovae** (N < 20 or highest z < 0.3): Ωm cannot be measured, so it is held at "
            "0.3 and only dM is fitted; dof = N − 1. The demo Level A (8 SNe) is such a case.",
            "**wCDM** adds a third knob w (the dark-energy equation of state); dof = N − 3.",
            "**none** skips the check.",
        ]
    )
    b.box(
        "say",
        [
            '"The consistency check is a sanity test: with our matrix the scatter of the Hubble diagram '
            'is what the errors predict (χ²/dof ≈ 1), and Ωm comes out where published analyses find it."'
        ],
    )

    b.chapter("α, β and the matrix before the distances")
    b.p("The matrix is the covariance of the errors in μ. But every μ is computed with α and β:")
    b.eq("μ = m_B − M + α·x1 − β·c", "α and β are not known exactly: they are measured from the same data")
    b.p(
        "So the tool "
        "first builds the matrix in terms of the measured numbers (m_B, x1, c) as six pieces, and can rebuild the "
        "μ matrix for **any** α and β:"
    )
    b.eq(
        "C(α, β) = V_0 + α²·V_a + β²·V_b + 2α·V_{0a} − 2β·V_{0b} − 2αβ·V_{ab}",
        "V_0, V_a, V_b: errors of m_B, x1, c;  V_{0a}, V_{0b}, V_{ab}: their correlations",
    )
    b.box(
        "analogy",
        [
            "Think of a recipe instead of a cake. The μ matrix is the cake baked with one choice of α "
            "and β. The six pieces are the recipe: with them the fit can bake the matrix again for "
            "every α and β it tries, and keep the one that fits best."
        ],
    )
    b.box(
        "example",
        [
            "One supernova with σ(m_B) = 0.03, σ(x1) = 0.20, σ(c) = 0.025 and no correlations:",
            "α = 0.14, β = 3.1: σμ² = 0.03² + 0.14²·0.20² + 3.1²·0.025² = 0.00090 + 0.00078 + 0.00601 "
            "= 0.00769 → σμ = 0.088 mag.",
            "α = 0.15, β = 3.0: σμ² = 0.00090 + 0.00090 + 0.00563 = 0.00743 → σμ = 0.086 mag.",
            "Same data, different α, β → a different matrix. That is why the fit rebuilds it each time.",
        ],
    )
    b.p(
        "**The order of the analysis:** light curves → m_B, x1, c and their covariance → α and β → the distances "
        "μ and their covariance. The final matrix uses the fitted α and β; the values on the first page "
        "are only a starting point."
    )
    b.h2("The fit")
    b.p(
        "α and β are the values that make the distances agree best with the redshifts: χ² = rᵀ C⁻¹ r is smallest. "
        "α and β are searched (Newton method), with the matrix rebuilt and factorised for every trial α, "
        "β. The ± errors come from the curvature of χ², so they include how the two pull on each other."
    )
    b.table(
        [
            ["Data", "sncov", "Published"],
            ["JLA (740 SNe)", "α 0.141 ± 0.006, β 3.10 ± 0.08", "α 0.141 ± 0.006, β 3.101 ± 0.075"],
            ["Blind test: 110 simulated raw light curves", "α 0.167 ± 0.012, β 3.25 ± 0.17", "truth: α 0.165, β 2.90"],
        ],
        [3.4, 3.6, 3.0],
        size=9,
    )
    b.box(
        "say",
        [
            "'From the survey's raw light curves the tool fits m_B, x1 and c, builds their covariance, and "
            "then uses it to find α and β. With them it builds the distances and the matrix of their errors. "
            "On the JLA data it gives the published α and β.'"
        ],
    )

    b.chapter("The error budget and what gets exported")
    b.p("The **error budget** shows, for every component, its typical (root-mean-square) contribution to σμ:")
    b.fig(
        P["budget"],
        13.5,
        "Error budget of the demo Level B data. Statistical pieces dominate; each "
        "systematic is about 0.01 mag or less — but shared.",
    )
    b.p("The **median σμ** tile in the app is the middle value of all supernovae's total errors:")
    b.fig(P["median"], 13, "Sort the errors and take the middle one.")
    b.table(
        [
            ["File", "Content"],
            ["covariance_total / _stat / _sys", "the matrices (.npy, .npz, .cov text, FITS)"],
            ["hubble_table.csv", "every supernova: z, μ, σμ (stat, sys, total)"],
            ["error_budget.csv", "the budget above"],
            ["validation.json", "the five checks and the numbers"],
            ["alpha_beta_fit.json", "the fitted α and β with their errors"],
            ["covariance_mB_x1_c.npz", "the six blocks: the matrix for any α, β"],
            ["covariance_per_supernova.csv", "each supernova's own m_B, x1, c matrix, one per row"],
            ["config_used.yaml", "every setting used: reproduce the run exactly"],
            ["provenance.json", "input files with checksums, software versions, timings"],
            ["report.html, figures/", "a readable report and the figures"],
        ],
        [3.5, 6],
    )

    # ================================================================== PART VI
    b.part(
        "The app, step by step",
        "What every screen shows and what to say about it",
        [
            "Start the app with `sncov app` or by double-clicking `Start_SN_Covariance_App.bat`. It opens in "
            "the browser; data stay on the computer."
        ],
    )

    def shot(name, w, cap):  # made by screenshots.py
        b.fig(str(IMG / f"{name}.png"), w, cap)

    b.chapter("Steps 1 and 2: light curves and their parameters")
    shot(
        "step1",
        12.5,
        "Step 1: upload the light curves and build. The five cards show the whole analysis and what is done.",
    )
    b.p(
        "Data that start later (SALT parameters or distances from a published sample) go under **No raw light "
        "curves? Start from a later step**. The steps that are not needed are marked."
    )
    shot("step2", 12.5, "Step 2: a light curve (points) with its SALT fit (lines), and the m_B, x1 and c it gives.")

    b.chapter("Step 3: Matrix 1, the light-curve parameter covariance matrix")
    shot("step3", 12, "Matrix 1: correlations of m_B, x1 and c. No α, β or distance is in it yet.")
    shot("step3_numbers", 12.5, "Each supernova has its own 3 × 3 matrix: choose one, and download it or all of them.")

    b.chapter("Step 4: the distances")
    shot("step4", 12.5, "α and β found from the data, one distance worked out in numbers, and the Hubble diagram.")

    b.chapter("Step 5: Matrix 2, the distance modulus covariance matrix")
    shot(
        "step5",
        12,
        "Matrix 2 of the demo with four surveys, here its systematic part as correlations: supernovae of one survey "
        "share the error of its calibration and form a red block.",
    )
    b.p(
        "Choose the total, the statistical or the systematic matrix, or a single source of error, as covariance or as "
        "correlation. Below the picture, **Read the numbers** shows any part of the matrix with its real values."
    )
    shot(
        "step5_numbers",
        12,
        "Ten supernovae in numbers: the squared errors on the diagonal, the shared errors beside it.",
    )
    shot("step5_budget", 12.5, "The error budget, and every systematic: applied or not, how large, and why not.")

    b.chapter("A new telescope, and α and β")
    b.p(
        "**Filter curves.** The curves of the large surveys are built in. A new telescope uploads its own on the first "
        "page: one file per filter with wavelength and transmission, named like the band in the light curves. They "
        "must describe the total response: filter, detector and optics."
    )
    b.p("**α and β** can be found in two ways, chosen on the first page:")
    b.table(
        [
            ["Choice", "When"],
            ["Fit them from these supernovae", "20 or more supernovae"],
            ["Use published values", "a small first sample, e.g. JLA: 0.141 and 3.101"],
        ],
        [3, 5],
    )

    b.chapter("Two methods: SALT and direct")
    b.p(
        "There are two ways from a light curve to a distance, and the first page offers both. **SALT** first measures "
        "m_B, x1 and c, then α and β turn them into the distance. The **direct** method (MLCS2k2) fits the distance itself, "
        "together with the shape Δ of the light curve and the dust A_V in the host galaxy. It uses no α and β."
    )
    shot("step1_choices", 12.5, "Both choices on the first page: the method, and with SALT how to get α and β.")
    b.table(
        [
            ["", "SALT", "Direct"],
            ["The fit gives", "m_B, x1, c", "the distance μ, with Δ and A_V"],
            ["α and β", "needed", "not used"],
            ["Matrix 1", "yes", "does not exist"],
            ["Matrix 2", "yes", "yes"],
            ["Best for", "all redshifts", "nearby, z below 0.15"],
        ],
        [2, 3.5, 3.5],
    )
    b.p(
        "Matrix 2 is needed in both: it holds the errors of the distances. On 148 real supernovae the two methods "
        "agree to about 0.06 mag. Build once with each and **4 · Distances** shows them side by side."
    )
    shot(
        "compare",
        12.5,
        "The same simulated light curves with both methods. Up to z = 0.15 (dashed line) they agree; beyond it the direct "
        "method drifts away.",
    )

    b.chapter("The settings panel")
    shot("settings", 6, "The settings, opened with » at the top left. A YAML config can fill every setting at once.")
    b.table(
        [
            ["Group", "What it controls"],
            ["Absolute magnitude and scatter", "M; fixed or fitted σ_int; host-mass step γ"],
            ["Statistical error model", "velocity, lensing, redshift errors, duplicates"],
            ["Quality cuts", "the limits of chapter 5"],
            ["Systematics", "which systematics, and their sizes"],
            ["Fit of α and β", "on or off; lowest redshift used to find them"],
            ["Light-curve fitting", "SALT model, band names, Milky Way dust (raw light curves only)"],
        ],
        [3, 6],
    )
    shot("settings_lightcurves", 6, "The settings for fitting light curves, opened.")

    b.chapter("Checks, Downloads and Help")
    b.table(
        [
            ["Tile", "Say it like this"],
            ["Supernovae", "how many made it into the matrix, after the quality cuts"],
            ["Matrix 2: passed", "the five mathematical checks all passed"],
            ["Median σμ", "a typical supernova's distance error; × 0.46 gives the percentage"],
            ["Condition number", "how safely the matrix can be inverted; small is good"],
            ["Started from", "the step where the data entered: light curves, parameters or distances"],
            ["Build time", "measured, including writing the files"],
        ],
        [2.5, 6],
    )
    b.box(
        "tip",
        [
            "The same run from the command line:",
            ("code", "sncov build demo\\B_salt_parameters.FITRES -c demo\\survey_config.yaml -o results_B"),
        ],
    )
    shot(
        "checks",
        12.5,
        "The five checks, and the consistency check: χ²/dof with its accepted range, and Ωm with its error.",
    )
    shot("downloads", 12.5, "Download everything as a zip, or single files. All are deleted when you close the page.")
    b.p("The Help tab lists the steps, the method and the accepted formats and column names, for quick reference.")

    # ================================================================== PART VII
    b.part(
        "Results, questions, words",
        "Real data, likely questions and a glossary",
        ["The tool has been run on the major published supernova samples."],
    )

    b.chapter("Results on real published data")
    b.table(
        [
            ["Sample", "Level", "N", "Condition", "χ²/dof", "Ωm (sncov)", "Ωm (published)"],
            ["Union3", "B (+ η derivatives)", "2087", "147", "1.036", "0.349 ± 0.030", "0.356 (UNITY)"],
            ["JLA", "B (+ 3N × 3N)", "740", "256", "0.925", "0.295 ± 0.033", "0.295 ± 0.034"],
            ["Pantheon+", "C (+ N × N)", "1590", "≈ 3000", "0.883", "0.332 ± 0.018", "0.334"],
            ["Pantheon+", "B", "1590", "91", "0.866", "0.347 ± 0.018", "—"],
            ["CfA3", "A (186 light curves)", "129", "199", "0.973", "held at 0.3", "—"],
        ],
        [1.5, 2.4, 0.8, 1.2, 1, 1.9, 1.9],
        size=9,
    )
    b.p(
        "For Union3 the tool's matrix was compared entry by entry with a separate calculation from the published errors: 0 of 4,355,569 "
        "entries differ (`tools/verify_matrix.py`), and a deliberately wrong β is detected."
    )

    b.chapter("Questions you may be asked")
    qa = [
        (
            "What does the tool produce?",
            "For each supernova a distance μ, and for the whole sample one N × N "
            "covariance matrix that holds both own and shared errors, checked and ready for a cosmology fit.",
        ),
        (
            "Why not only a list of errors?",
            "Shared errors (calibration, dust maps, redshift systems) do not "
            "average away. Only a matrix records that supernovae move together.",
        ),
        (
            "What does 'validation passed' mean?",
            "The matrix is finite, symmetric, has positive errors, every "
            "combination has a positive error² and the Cholesky split works.",
        ),
        (
            "Is the Ωm the tool prints a result?",
            "No. It is only a sanity test of the matrix. Measuring the "
            "universe is the next step, done by whoever uses the matrix.",
        ),
        (
            "Why keep α and β free?",
            "Because they are measured from the same data. The six (m_B, x1, c) blocks let the fit rebuild the matrix for any α, β.",
        ),
        (
            "Does the tool measure the Hubble constant?",
            "No. It builds the covariance matrix, and the matrix is the input for such a measurement.",
        ),
        (
            "What if the data are in an unusual format?",
            "The reader recognises CSV, text, FITS, HDF5, Excel, "
            "SNANA and more, and the column mapping can be corrected in the app.",
        ),
        (
            "Can the result be reproduced?",
            "Yes: config_used.yaml plus the input files reproduce it exactly; "
            "provenance.json records checksums and versions.",
        ),
        (
            "How long does it take?",
            "About a second for a few hundred supernovae and half a minute for the 2087 of Union3. "
            "Fitting raw light curves takes longer: about 1.5 minutes for 186. A computer that is busy with other "
            "programs needs two to three times as long.",
        ),
    ]
    for q, a in qa:
        b.h3(q)
        b.p(a)

    b.chapter("Glossary")
    b.table(
        [
            ["Word", "Meaning"],
            ["Supernova (Type Ia)", "an exploding white dwarf; nearly standard brightness"],
            ["Redshift z", "stretch of light by the expansion; larger z = farther"],
            ["Magnitude", "logarithmic brightness; larger = fainter"],
            ["Distance modulus μ", "m − M; a logarithmic distance"],
            ["Light curve", "brightness against time"],
            ["SALT3", "the standard model of a Type Ia light curve"],
            ["x0, x1, c, t0", "brightness scale, stretch, colour, peak date"],
            ["m_B", "peak magnitude, −2.5 log10(x0) + 10.635"],
            ["Tripp relation", "μ = m_B − M + αx1 − βc (+ corrections)"],
            ["σ (sigma)", "an error (one standard deviation); σ² its square"],
            ["Covariance", "the shared part of two errors"],
            ["Correlation ρ", "covariance scaled to −1…+1"],
            ["Statistical error", "random, belongs to one supernova"],
            ["Systematic error", "one cause, shared by many supernovae"],
            ["Intrinsic scatter σ_int", "natural spread of supernova brightness"],
            ["Positive-definite", "every combination has a positive error²"],
            ["Cholesky", "the split C = L Lᵀ; works only for positive-definite C"],
            ["Eigenvalue", "error² of an independent direction of the matrix"],
            ["Condition number", "largest ÷ smallest eigenvalue"],
            ["χ² (chi-square)", "sum of squared, error-weighted residuals"],
            ["dof", "degrees of freedom: data points minus fitted knobs"],
            ["Ωm", "matter density parameter of the universe"],
        ],
        [3, 7],
        pad=1.6,
    )

    bad = glyph_check(b.texts)
    if bad:
        print("warning, glyphs missing from the fonts:", "".join(sorted(bad)))
    Doc(str(out), "sncov, explained: a visual guide", header="sncov · visual guide").multiBuild(b.grouped())
    print("wrote", out)


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "sncov_visual_guide.pdf")
