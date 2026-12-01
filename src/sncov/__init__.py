"""sncov - Type Ia supernova distance covariance toolkit.

Quick start
-----------
>>> import sncov
>>> res = sncov.run(["my_supernovae.csv"])          # any supported format
>>> res.covariance.cov                              # N x N matrix [mag^2]
>>> res.export("output/")                           # .cov/.npz/.fits/.csv + report.html
"""
__version__ = "1.0.0"

from .config import Config, default_config  # noqa: E402
from .readers import load, load_many  # noqa: E402
from .schema import DataLevel  # noqa: E402
from .validation import validate, nearest_psd  # noqa: E402
from .covariance import build_covariance  # noqa: E402
from .pipeline import run, RunResult, PipelineError  # noqa: E402

__all__ = ["Config", "default_config", "load", "load_many", "DataLevel", "validate", "nearest_psd",
           "build_covariance", "run", "RunResult", "PipelineError", "__version__"]
