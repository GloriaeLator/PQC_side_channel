"""Shared data-directory resolver for the Kyber PWM side-channel scripts.

All scripts read/write their arrays and result JSONs under one directory, `D`.
Override it with the KYBER_DATA environment variable; otherwise it defaults to
`code/data/` next to this file.

Expected contents of the data dir:
  U.npy        (30001 x 256 int)    public inputs, from convert_data.py
  T.npy        (30001 x 1500 float) power traces,  from convert_data.py
  u_fit.npy    [slope, intercept]   u-load sample schedule  (fit_u.py)
  k1_fit.npy   [slope, intercept]   k1/phase-2 sample schedule (fit_period.py)
  *.json       result files written by the recovery scripts
"""
import os

D = os.environ.get(
    "KYBER_DATA",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
) + os.sep
