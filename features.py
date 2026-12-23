"""Turns movies_model.csv into numbers the network can read. Used by train.py and later by the GUI."""
import numpy as np
import pandas as pd

LANGS = ["en", "fr", "hi", "ru", "es", "ja", "zh", "ko", "tr"]
COUNTRIES = ["United States of America", "United Kingdom", "France", "India", "China", "Japan", "Russia"]
HISTORY = [("director", "|", "director"), ("actors", "|", "actor"),
           ("production_companies", ", ", "studio"), ("collection", "|", "series")]

def history(df, col, sep, name):
    """Count and average log revenue of STRICTLY EARLIER films by the same person, studio or series."""
    t = pd.DataFrame({"row": df.index, "date": df.date, "y": np.log10(df.revenue),
                      "key": df[col].fillna("").str.split(sep, regex=False)}).explode("key")
    t = t[t.key != ""]
    day = t.groupby(["key", "date"]).y.agg(["sum", "count"]).sort_index()
    past = day.groupby(level="key").cumsum() - day
    t = t.join(past, on=["key", "date"])
    t["mean"] = t["sum"] / t["count"].where(t["count"] > 0)
    g = t.groupby("row")
    out = pd.DataFrame({f"{name}_n": g["count"].max(), f"{name}_rev": g["mean"].mean()}).reindex(df.index)
    out[f"{name}_known"] = out[f"{name}_rev"].notna().astype(int)
    return out.fillna(0)

def build_features(df):
    df = df.reset_index(drop=True)
    df["date"] = pd.to_datetime(df.release_date)
    X = pd.DataFrame({"log_budget": np.log10(df.budget), "runtime": df.runtime, "year": df.date.dt.year,
                      "month_sin": np.sin(2 * np.pi * df.date.dt.month / 12),
                      "month_cos": np.cos(2 * np.pi * df.date.dt.month / 12),
                      "is_sequel": df.keywords.fillna("").str.contains("sequel").astype(int)})
    X = X.join(df.genres.str.get_dummies(sep=", ").add_prefix("genre_"))
    for lang in LANGS:
        X[f"lang_{lang}"] = (df.original_language == lang).astype(int)
    for c in COUNTRIES:
        X[f"country_{c}"] = df.production_countries.fillna("").str.contains(c).astype(int)
    for col, sep, name in HISTORY:
        X = X.join(history(df, col, sep, name))
    return X
