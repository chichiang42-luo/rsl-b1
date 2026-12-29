"""Set native thread counts before importing numerical packages in CLI processes."""
import os


def configure():
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = os.environ.get("RSL_EVAL_THREADS", "2")
