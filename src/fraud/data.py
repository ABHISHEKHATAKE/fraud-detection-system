"""Data sources.

Two sources produce the *same canonical schema*, so the rest of the pipeline never
needs to know where the data came from:

    transaction_id, timestamp, card_id, amount, merchant_category, channel,
    country, device_id, email_domain, is_fraud

* ``generate_synthetic`` - realistic simulator with three fraud typologies
  (account takeover, card testing, device-sharing fraud rings) and *concept drift*
  (ring fraud grows late in the timeline while account takeover fades).
* ``load_ieee`` - maps the Kaggle IEEE-CIS Fraud Detection files to the same schema.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL_COLUMNS = [
    "transaction_id", "timestamp", "card_id", "amount", "merchant_category",
    "channel", "country", "device_id", "email_domain", "is_fraud",
]

CATEGORIES = ["grocery", "fuel", "restaurant", "travel", "electronics",
              "fashion", "utilities", "entertainment", "gift_cards", "crypto"]
CAT_P = np.array([0.25, 0.12, 0.18, 0.06, 0.08, 0.12, 0.09, 0.07, 0.02, 0.01])
CAT_P = CAT_P / CAT_P.sum()
POS_CATS = {"grocery", "fuel", "restaurant"}
EMAILS = ["gmail.com", "yahoo.com", "outlook.com", "rediffmail.com", "icloud.com",
          "proton.me", "tempmail.xyz", "mailnesia.net"]
EMAIL_P = np.array([0.52, 0.16, 0.12, 0.10, 0.06, 0.025, 0.01, 0.005])
EMAIL_P = EMAIL_P / EMAIL_P.sum()
FOREIGN = ["AE", "US", "GB", "SG", "NG", "RU"]
HOUR_P = np.array([1, 1, 1, 1, 1, 2, 4, 6, 8, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 7, 5, 3, 2], dtype=float)
HOUR_P = HOUR_P / HOUR_P.sum()
START = pd.Timestamp("2024-01-01")


def _hours_to_seconds(rng, n):
    """Sample intra-day second offsets following a realistic daily rhythm."""
    hours = rng.choice(24, size=n, p=HOUR_P)
    return hours * 3600 + rng.integers(0, 3600, size=n)


def generate_synthetic(n_cards: int = 3000, n_days: int = 150, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    T = n_days * 86400

    # ---- card population -------------------------------------------------
    scale = rng.lognormal(np.log(1200), 0.5, n_cards)            # typical basket (INR)
    rate = rng.gamma(2.0, 0.35 / 2.0, n_cards)                   # txns / day
    home = np.where(rng.random(n_cards) < 0.95, "IN", rng.choice(FOREIGN, n_cards))
    email = rng.choice(EMAILS, n_cards, p=EMAIL_P)
    dev_a = np.array([f"D{c:05d}A" for c in range(n_cards)], dtype=object)
    dev_b = np.array([f"D{c:05d}B" for c in range(n_cards)], dtype=object)
    shared = rng.random(n_cards) < 0.04                           # families sharing a tablet
    for c in np.where(shared)[0]:
        if c > 0:
            dev_a[c] = dev_a[c - 1]
    terminals = np.array([f"T{i:04d}" for i in range(600)], dtype=object)

    frames = []

    def add(card, ts, amount, cat, channel, country, device, mail, fraud):
        n = len(ts)
        frames.append(pd.DataFrame({
            "timestamp_s": ts, "card_id": np.full(n, card), "amount": amount,
            "merchant_category": cat, "channel": channel, "country": country,
            "device_id": device, "email_domain": mail, "is_fraud": np.full(n, fraud, dtype=int),
        }))

    # ---- legitimate behaviour ---------------------------------------------
    for c in range(n_cards):
        n = rng.poisson(rate[c] * n_days)
        if n == 0:
            continue
        ts = rng.integers(0, n_days, n) * 86400 + _hours_to_seconds(rng, n)
        cat = rng.choice(CATEGORIES, n, p=CAT_P)
        is_pos_cat = np.isin(cat, list(POS_CATS))
        online = np.where(is_pos_cat, rng.random(n) < 0.30, rng.random(n) < 0.88)
        channel = np.where(online, "online", "pos")
        dev = np.where(rng.random(n) < 0.8, dev_a[c], dev_b[c]).astype(object)
        new_dev = rng.random(n) < 0.04                              # legit new phone, etc.
        dev[new_dev] = [f"DL{rng.integers(10**9)}" for _ in range(new_dev.sum())]
        pos = ~online
        dev[pos] = rng.choice(terminals, pos.sum())
        country = np.where(rng.random(n) < 0.97, home[c], rng.choice(FOREIGN, n))
        amt = rng.lognormal(np.log(scale[c]), 0.8, n)
        add(c, ts, amt, cat, channel, country, dev, np.full(n, email[c], dtype=object), 0)

    # ---- legitimate LOOK-ALIKES (hard negatives): sprees and trips ----------
    for c in range(n_cards):
        for _ in range(rng.poisson(rate[c] * n_days * 0.04)):       # bursty legit shopping (sales, gifts)
            k = rng.integers(2, 6)
            ts = rng.integers(0, n_days) * 86400 + _hours_to_seconds(rng, 1)[0] + rng.exponential(300, k).cumsum().astype(int)
            cat = rng.choice(["electronics", "fashion", "travel", "gift_cards"], k)
            add(c, ts, scale[c] * rng.lognormal(0.6, 0.6, k), cat, np.full(k, "online"),
                np.full(k, home[c], dtype=object), np.full(k, dev_a[c], dtype=object),
                np.full(k, email[c], dtype=object), 0)
        if rng.random() < 0.08:                                     # legit trip abroad on a new phone/SIM
            t0 = rng.integers(0, n_days - 8) * 86400
            n = rng.integers(4, 12)
            ts = t0 + np.sort(rng.integers(0, 7 * 86400, n))
            cat = rng.choice(["travel", "restaurant", "fashion", "electronics"], n)
            online = rng.random(n) < 0.5
            dev = np.where(online, f"DT{rng.integers(10**9)}", rng.choice(terminals, n)).astype(object)
            add(c, ts, scale[c] * rng.lognormal(0.3, 0.6, n), cat, np.where(online, "online", "pos"),
                np.full(n, rng.choice(FOREIGN), dtype=object), dev, np.full(n, email[c], dtype=object), 0)

    # ---- fraud typology 1: account takeover (fades over time) -------------
    for _ in range(int(0.04 * n_cards)):
        start = rng.integers(0, int(T * 0.97))
        if start > 0.7 * T and rng.random() < 0.6:                  # drift: ATO declines late
            continue
        c = rng.integers(0, n_cards)
        stealth = rng.random() < 0.45                               # hard cases: normal-looking
        k = rng.integers(2, 4) if stealth else rng.integers(3, 9)
        gaps = rng.exponential(600, k).cumsum()
        night = (rng.random() < 0.65) and not stealth
        if night:
            start = (start // 86400) * 86400 + int(rng.integers(0, 6)) * 3600 + int(rng.integers(0, 3600))
        ts = start + gaps.astype(int)
        mult = rng.lognormal(0.0, 0.5, k) if stealth else rng.lognormal(np.log(4.0), 0.5, k)
        cat = rng.choice(["electronics", "gift_cards", "crypto", "travel", "fashion"], k)
        country = np.where(rng.random(k) < (0.08 if stealth else 0.5), rng.choice(FOREIGN, k), home[c])
        dev = np.full(k, f"DX{rng.integers(10**9)}", dtype=object)
        mail = np.where(rng.random(k) < (0.1 if stealth else 0.6), EMAILS[6], email[c]).astype(object)
        add(c, ts, scale[c] * mult, cat, np.full(k, "online"), country, dev, mail, 1)

    # ---- fraud typology 2: card testing bots (shared bot devices) ----------
    bots = [f"DB{i:03d}" for i in range(10)]
    for _ in range(int(0.015 * n_cards) + 5):
        c = rng.integers(0, n_cards)
        k = rng.integers(5, 15)
        start = rng.integers(0, int(T * 0.98))
        ts = start + rng.exponential(float(rng.choice([45, 300])), k).cumsum().astype(int)
        amt = rng.uniform(10, 450, k)
        cat = rng.choice(["entertainment", "gift_cards", "utilities"], k)
        if rng.random() < 0.4:                                      # cash-out after successful test
            amt[-1] = rng.uniform(3000, 15000)
            cat[-1] = "electronics"
        country = np.where(rng.random(k) < 0.35, rng.choice(FOREIGN, k), home[c])
        mail = np.where(rng.random(k) < 0.4, rng.choice(EMAILS[5:], k), email[c]).astype(object)
        dev = np.full(k, rng.choice(bots), dtype=object)
        add(c, ts, amt, cat, np.full(k, "online"), country, dev, mail, 1)

    # ---- fraud typology 3: device-sharing rings (grow late = concept drift) -
    for r in range(14):
        dev = f"DR{r:03d}"
        t0 = rng.integers(int(0.30 * T), int(0.93 * T))             # most rings appear late
        for c in rng.choice(n_cards, rng.integers(8, 26), replace=False):
            k = rng.integers(2, 6)
            ts = t0 + np.sort(rng.integers(0, 6 * 86400, k)) + (rng.integers(9, 22) * 3600)
            amt = scale[c] * rng.lognormal(0.3, 0.5, k)             # looks like normal spend
            cat = rng.choice(["electronics", "fashion", "gift_cards", "grocery"], k)
            mail = np.where(rng.random(k) < 0.8, email[c], EMAILS[4]).astype(object)
            add(c, ts, amt, cat, np.full(k, "online"), np.full(k, home[c], dtype=object),
                np.full(k, dev, dtype=object), mail, 1)

    # ---- fraud typology 4: near-undetectable (friendly fraud / insider / perfect mimicry)
    for _ in range(int(0.035 * n_cards)):
        c = rng.integers(0, n_cards)
        t = rng.integers(0, T)
        add(c, np.array([t]), np.array([scale[c] * rng.lognormal(0.2, 0.6)]),
            rng.choice(CATEGORIES, 1, p=CAT_P), np.array(["online"]), np.array([home[c]], dtype=object),
            np.array([dev_a[c]], dtype=object), np.array([email[c]], dtype=object), 1)

    # ---- fraud typology 5: counterfeit card at POS (impossible-travel bursts) --
    for _ in range(int(0.012 * n_cards) + 3):
        c = rng.integers(0, n_cards)
        k = rng.integers(2, 5)
        start = rng.integers(0, int(T * 0.98))
        ts = start + rng.exponential(900, k).cumsum().astype(int)
        add(c, ts, scale[c] * rng.lognormal(0.9, 0.6, k), rng.choice(["electronics", "fashion", "fuel", "grocery"], k),
            np.full(k, "pos"), np.full(k, rng.choice(FOREIGN), dtype=object),
            rng.choice(terminals, k), np.full(k, email[c], dtype=object), 1)

    df = pd.concat(frames, ignore_index=True)
    df = df[df["timestamp_s"] < T].copy()
    df["amount"] = df["amount"].round(2)
    df["timestamp"] = START + pd.to_timedelta(df["timestamp_s"], unit="s")
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df["transaction_id"] = np.arange(len(df))
    return df[CANONICAL_COLUMNS]


def _select_v(tr: pd.DataFrame, v_cols: list, max_cols: int, null_max=0.5, corr_max=0.95) -> list:
    """Pick up to `max_cols` of IEEE's 339 highly collinear V columns - WITHOUT using labels.

    Statistics come from the first 60% of time only (the training period): keep columns with
    <= 50% missing, visit them from least to most missing, and skip any column correlated
    > 0.95 with one already chosen.
    """
    ref = tr.loc[tr["TransactionDT"] <= tr["TransactionDT"].quantile(0.6), v_cols]
    keep = [c for c in v_cols if ref[c].isna().mean() <= null_max and ref[c].nunique() > 1]
    keep.sort(key=lambda c: ref[c].isna().mean())
    sample = ref[keep].sample(min(len(ref), 50_000), random_state=0)
    corr = np.nan_to_num(sample.corr().abs().to_numpy())
    chosen: list[int] = []
    for i in range(len(keep)):
        if len(chosen) >= max_cols:
            break
        if not chosen or corr[i, chosen].max() < corr_max:
            chosen.append(i)
    return [keep[i] for i in chosen]


def load_ieee(directory: str | Path, extra: dict | None = None) -> pd.DataFrame:
    """Map IEEE-CIS (Kaggle) files to the canonical schema (+ optional extra columns).

    IEEE-CIS has no card id, so (as in many winning solutions) we proxy a card with
    card1 + card2 + card3 + card5 + addr1. TransactionDT is seconds from an unknown
    reference date; we anchor it at 2017-12-01 (the competition's documented start).

    `extra` (config: data.ieee_extra) adds Vesta's engineered columns as model inputs:
        c, d      : counting / time-delta columns C1-C14, D1-D15      -> numeric  (prefix x_)
        m         : match flags M1-M9 (T/F -> 1/0; M4 is categorical)  -> x_ / cx_
        v_max     : keep at most N de-duplicated V columns             -> numeric  (prefix x_)
        categorical: e.g. [card4, card6, R_emaildomain]                -> cx_
    """
    import re

    d = Path(directory)
    extra = extra or {}
    on = bool(extra.get("enabled", False))
    path = d / "train_transaction.csv"
    header = pd.read_csv(path, nrows=0).columns.tolist()

    base = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD", "card1", "card2",
            "card3", "card5", "addr1", "addr2", "P_emaildomain"]
    cd_cols, m_cols, v_all, cat_extra = [], [], [], []
    if on:
        if extra.get("c", True):
            cd_cols += [f"C{i}" for i in range(1, 15)]
        if extra.get("d", True):
            cd_cols += [f"D{i}" for i in range(1, 16)]
        if extra.get("m", True):
            m_cols = [f"M{i}" for i in range(1, 10)]
        if extra.get("v_max", 0) > 0:
            v_all = [c for c in header if re.fullmatch(r"V\d+", c)]
        cat_extra = list(extra.get("categorical", []))
    wanted = base + cd_cols + m_cols + v_all + cat_extra
    usecols = [c for c in dict.fromkeys(wanted) if c in header]
    dtypes = {c: "float32" for c in cd_cols + v_all if c in header}      # float32 keeps RAM manageable
    tr = pd.read_csv(path, usecols=usecols, dtype=dtypes)

    idf = d / "train_identity.csv"
    if idf.exists():
        ident = pd.read_csv(idf, usecols=["TransactionID", "DeviceInfo", "DeviceType"])
        tr = tr.merge(ident, on="TransactionID", how="left")
    else:
        tr["DeviceInfo"], tr["DeviceType"] = np.nan, np.nan

    parts = [tr[c].fillna(-1).astype(str) for c in ["card1", "card2", "card3", "card5", "addr1"]]
    card = parts[0]
    for part in parts[1:]:                       # vectorised concat (fast on 590k rows)
        card = card + "_" + part
    out = pd.DataFrame({
        "transaction_id": tr["TransactionID"],
        "timestamp": pd.Timestamp("2017-12-01") + pd.to_timedelta(tr["TransactionDT"], unit="s"),
        "card_id": card,
        "amount": tr["TransactionAmt"],
        "merchant_category": tr["ProductCD"].fillna("unknown").astype(str),
        "channel": tr["DeviceType"].fillna("unknown").astype(str),
        "country": tr["addr2"].fillna(-1).astype(str),
        "device_id": tr["DeviceInfo"],
        "email_domain": tr["P_emaildomain"].fillna("unknown").astype(str),
        "is_fraud": tr["isFraud"].astype(int),
    })

    extras = {}
    for c in [c for c in cd_cols if c in tr.columns]:
        extras[f"x_{c}"] = tr[c].astype("float32")
    for c in [c for c in m_cols if c in tr.columns]:
        vals = set(tr[c].dropna().unique())
        if vals <= {"T", "F"}:
            extras[f"x_{c}"] = tr[c].map({"T": 1.0, "F": 0.0}).astype("float32")
        else:                                    # e.g. M4 has values M0 / M1 / M2
            extras[f"cx_{c}"] = tr[c].fillna("unknown").astype(str)
    if v_all:
        for c in _select_v(tr, v_all, extra.get("v_max", 50)):
            extras[f"x_{c}"] = tr[c].astype("float32")
    for c in [c for c in cat_extra if c in tr.columns]:
        extras[f"cx_{c}"] = tr[c].fillna("unknown").astype(str)
    if extras:
        out = pd.concat([out, pd.DataFrame(extras, index=out.index)], axis=1)
    return out.sort_values("timestamp", kind="stable").reset_index(drop=True)


def load_dataset(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    if d["source"] == "ieee":
        return load_ieee(d["ieee_dir"], d.get("ieee_extra"))
    return generate_synthetic(d["n_cards"], d["n_days"], cfg.get("seed", 42))
