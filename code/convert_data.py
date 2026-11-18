"""Convert the challenge CSVs into fast .npy arrays in the data dir.

Usage:
    python convert_data.py /path/to/csv_dir      # writes U.npy, T.npy into $KYBER_DATA

The CSVs have a header row whose column names are value-mangled duplicates
(pandas appends .1/.2/...); the first physical row is real data, so we read the
header manually, strip the ".<n>" suffixes, and treat it as row 0.
"""
import sys, os, re, time
import numpy as np
import pandas as pd
from _paths import D

SRC = (sys.argv[1] if len(sys.argv) > 1 else ".").rstrip("/") + "/"
os.makedirs(D, exist_ok=True)

def load(fname, dtype):
    with open(fname) as fh:
        first = [re.sub(r"\.\d+$", "", x) for x in fh.readline().strip().split(",")]
    first = np.array(first, dtype=np.float64)
    rest = pd.read_csv(fname, header=None, skiprows=1, dtype=np.float64).to_numpy()
    return np.vstack([first, rest]).astype(dtype)

t0 = time.time()
u = load(SRC + "polynomials_U.csv", np.int32)
np.save(D + "U.npy", u)
print("U", u.shape, "min", u.min(), "max", u.max(), "t", round(time.time() - t0, 1), flush=True)

t1 = time.time()
tr = load(SRC + "cw305_traces_ML_KEM_PWM.csv", np.float32)
np.save(D + "T.npy", tr)
print("T", tr.shape, "t", round(time.time() - t1, 1), flush=True)
print("DONE", round(time.time() - t0, 1))
