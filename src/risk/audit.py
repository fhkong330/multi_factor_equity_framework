"""Original checksum and conservative monthly-availability utilities only.
The private historical source-audit runner is not distributed.
"""
from pathlib import Path
from datetime import date
import hashlib
import pandas as pd

def checksum(path):
    with Path(path).open("rb") as stream: return hashlib.file_digest(stream,"sha256").hexdigest()

def assumed_available_on(month,complete_delay=1):
    """One full intervening month by default: Dec observation -> Feb 1 bound.

    Date-only convention is strictly prior to the decision date. This is NOT
    an assertion of actual releases. No factor economic month is shifted.
    """
    if type(complete_delay) is not int or complete_delay<0: raise ValueError("Nonnegative integer delay required.")
    return (pd.Period(month,freq="M")+complete_delay+1).start_time.date()

def known_months(factors,decision,complete_delay=1):
    if type(decision) is not date: raise ValueError("Decision must be a calendar date.")
    return pd.PeriodIndex([m for m in factors.index if assumed_available_on(m,complete_delay)<decision],freq="M")
