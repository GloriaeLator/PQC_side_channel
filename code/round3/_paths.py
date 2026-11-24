"""Data-directory resolver (see code/_paths.py). Defaults to code/data/."""
import os

D = os.environ.get(
    "KYBER_DATA",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"),
) + os.sep
