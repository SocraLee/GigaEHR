"""GigaEHR package.

Importing it caps the BLAS / OpenMP threads of the process at GIGAEHR_NUM_THREADS
(default 12; 0 or "all" = no cap). Import it before numpy, sklearn or xgboost.
"""
import os

_DEFAULT_THREADS = "12"


def _cpu_budget() -> int:
    raw = os.environ.get("GIGAEHR_NUM_THREADS", _DEFAULT_THREADS).strip().lower()
    if raw in ("0", "all", ""):
        return 0                                   # no cap
    try:
        return max(1, int(raw))
    except ValueError:
        return int(_DEFAULT_THREADS)


NUM_THREADS = _cpu_budget()

if NUM_THREADS:                                    # must be set before numpy is imported
    for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_var, str(NUM_THREADS))
