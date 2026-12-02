"""Load a touchpoint log and cut it into customer journeys.

A journey starts on a new user and on the row after every conversion, so a user
who converts twice contributes two journeys plus any unconverted tail. The tail
matters: the Markov chain needs non-converting journeys to estimate the NULL
absorption probability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("cookie", "time", "interaction", "conversion",
                    "conversion_value", "channel")


def build_journeys(data_path, time_format="%Y-%m-%dT%H:%M:%SZ"):
    """Read the touchpoint CSV and return a dict of journey-level arrays.

    Returned keys
    -------------
    channels   list[str]            channel names, sorted; index = channel code
    ch         int64[n_touch]       channel code per touchpoint
    t          int64[n_touch]       unix seconds per touchpoint
    jid        int64[n_touch]       journey index per touchpoint
    starts     int64[n_journey]     first touchpoint row of each journey
    ends       int64[n_journey]     last touchpoint row of each journey
    j_conv     bool[n_journey]      did the journey convert?
    j_val      float[n_journey]     conversion value (0 if it did not convert)
    j_len      int64[n_journey]     touchpoints in the journey
    j_end_t    int64[n_journey]     unix seconds of the journey's last touchpoint
    j_mask     int64[n_journey]     bitmask of the distinct channels used
    """
    df = pd.read_csv(data_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{data_path}: missing column(s) {missing}")

    df["time"] = pd.to_datetime(df["time"], format=time_format)
    df = df.sort_values(["cookie", "time"], kind="mergesort").reset_index(drop=True)

    channels = sorted(df["channel"].unique())
    code = {c: i for i, c in enumerate(channels)}
    ch = df["channel"].map(code).to_numpy(np.int64)
    conv = df["conversion"].to_numpy() == 1
    val = df["conversion_value"].to_numpy(float)
    t = df["time"].to_numpy("datetime64[s]").astype(np.int64)
    user = df["cookie"].to_numpy()

    new = np.empty(len(df), bool)
    new[0] = True
    new[1:] = (user[1:] != user[:-1]) | conv[:-1]
    jid = np.cumsum(new) - 1
    n_j = int(jid[-1]) + 1

    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], len(df)) - 1

    j_mask = np.zeros(n_j, np.int64)
    np.bitwise_or.at(j_mask, jid, (1 << ch))

    j_conv = conv[ends]
    return {
        "df": df,
        "channels": channels,
        "ch": ch,
        "t": t,
        "val": val,
        "jid": jid,
        "n_j": n_j,
        "starts": starts,
        "ends": ends,
        "j_conv": j_conv,
        "j_val": np.where(j_conv, val[ends], 0.0),
        "j_len": ends - starts + 1,
        "j_end_t": t[ends],
        "j_mask": j_mask,
        "n_users": int(df["cookie"].nunique()),
    }
