"""sncov - Type Ia supernova distance covariance toolkit.

Quick start
-----------
>>> import sncov
>>> res = sncov.run(["my_supernovae.csv"])          # any supported format
>>> res.covariance.cov                              # N x N matrix [mag^2]
>>> res.export("output/")                           # .cov/.npz/.fits/.csv + report.html
"""

__version__ = "1.1.0"

from .config import Config, default_config
from .covariance import build_covariance
from .pipeline import PipelineError, RunResult, run
from .readers import load, load_many
from .schema import DataLevel
from .validation import nearest_psd, validate

__all__ = [
    "Config",
    "default_config",
    "load",
    "load_many",
    "DataLevel",
    "validate",
    "nearest_psd",
    "build_covariance",
    "run",
    "RunResult",
    "PipelineError",
    "__version__",
]
