# Documents

**New here?** Read the visual guide first, then the step-by-step document.

| Document | For whom | What it holds |
|---|---|---|
| [sncov_presentation.pdf](sncov_presentation.pdf) | the audience of a talk | the slides: every method, from the first number to the finished cell; for the speaker, [the same with what to say](sncov_presentation_notes.pdf) |
| [sncov_cell_by_cell.pdf](sncov_cell_by_cell.pdf) | faculty, reviewers | **every method of the tool**: how the value of a matrix cell comes about, each calculation written out; with a [map of the methods](sncov_method_map.png) |
| [sncov_step_by_step.pdf](sncov_step_by_step.pdf) | anyone, 8 pages | the main route only: one supernova from its light curve to its cell, with the [flow chart](sncov_flow_chart.png) |
| [sncov_visual_guide.pdf](sncov_visual_guide.pdf) | readers without a physics background | an illustrated explanation of every step and every screen |
| [DOCUMENTATION.md](DOCUMENTATION.md) ([PDF](sncov_documentation.pdf)) | users | installation, the app, the command line, Python, settings, files, limits, common problems |
| [METHOD.md](METHOD.md) | scientists | every formula, its source and its place in the code |
| [REQUIREMENTS.md](REQUIREMENTS.md) | reviewers | what the software must do, and the tests that prove it |
| [DESIGN.md](DESIGN.md) | developers | how the software is built, conventions, error handling |
| [VERIFICATION.md](VERIFICATION.md) | reviewers | how the results were checked, what was found, known limits |
| [TEST_REPORT.md](../validation/TEST_REPORT.md), [validation_report.html](../validation/validation_report.html) | reviewers | the results of the last complete test run |
| [DEMO_GUIDE.md](../demo/DEMO_GUIDE.md) | whoever shows the app | a demonstration, click by click |
| [archive/](archive/README.md) | | the study guide of version 1.0.0, no longer updated |

`python docs/build/build_docs.py` writes all PDF documents, the flow chart and the slides again. All numbers in them are
calculated by sncov during that run. `python docs/build/screenshots.py` takes the pictures of the app again.
