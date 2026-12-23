"""Loads the trained network and predicts new films."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from features import build_features

TEXT = ["title", "release_date", "genres", "original_language", "production_countries",
        "director", "actors", "production_companies", "collection", "keywords"]

def number(value):
    """Accepts 160000000, '160,000,000', '$160.000.000'. Returns NaN if empty or unreadable."""
    try:
        return float(value)
    except (ValueError, TypeError):
        digits = str(value).replace("$", "").replace(",", "").replace(".", "").replace(" ", "")
        return float(digits) if digits.isdigit() else np.nan

def names(value, sep):
    return sep.join(p.strip() for p in str(value).replace("|", ",").split(",") if p.strip())

class Predictor:
    def __init__(self):
        saved = torch.load("model.pt", weights_only=True)
        self.columns, self.limit = saved["columns"], saved["limit"]
        self.mean, self.std = saved["mean"], saved["std"]
        self.net = nn.Sequential(nn.Linear(len(self.columns), saved["hidden"]), nn.ReLU(),
                                 nn.Linear(saved["hidden"], 1))
        self.net.load_state_dict(saved["state"])
        self.films = pd.read_csv("movies_model.csv")   # used to look up track records

    def predict(self, films):
        """films: list of dicts. Returns a list of (title, probability, decision, warnings)."""
        rows, notes = [], []
        genres = {c[6:].lower(): c[6:] for c in self.columns if c.startswith("genre_")}
        for f in films:
            row = {k: "" if pd.isna(f.get(k, "")) else str(f.get(k, "")).strip() for k in TEXT}
            warn = []
            row["budget"], row["runtime"] = number(f.get("budget")), number(f.get("runtime"))
            if not row["budget"] > 0:
                notes.append(["no budget: cannot predict"]); rows.append(None); continue
            if not 10_000 <= row["budget"] <= 500_000_000:
                warn.append("unusual budget")
            if not row["runtime"] > 0:
                row["runtime"] = self.films.runtime.median(); warn.append("runtime missing, typical value used")
            elif not 60 <= row["runtime"] <= 240:
                warn.append("unusual runtime")
            text = row["release_date"]
            date = pd.to_datetime(text, errors="coerce", dayfirst="." in text)
            if pd.isna(date):
                date = pd.Timestamp.today(); warn.append("date missing or unreadable, today used")
            row["release_date"] = date.strftime("%Y-%m-%d")
            wanted = names(row["genres"], ",").split(",")
            unknown = [g for g in wanted if g and g.lower() not in genres]
            if unknown:
                warn.append("unknown genre ignored: " + ", ".join(unknown))
            row["genres"] = ", ".join(genres[g.lower()] for g in wanted if g.lower() in genres)
            if not row["genres"]:
                warn.append("no genre")
            row["director"], row["actors"] = names(row["director"], "|"), names(row["actors"], "|")
            row["actors"] = "|".join(row["actors"].split("|")[:3])
            row["production_companies"] = names(row["production_companies"], ", ")
            row["revenue"] = np.nan   # the answer is never given to the model
            rows.append(row); notes.append(warn)

        good = [r for r in rows if r is not None]
        probs = []
        if good:
            all_films = pd.concat([self.films, pd.DataFrame(good)], ignore_index=True)
            X = build_features(all_films).tail(len(good)).reindex(columns=self.columns, fill_value=0)
            X = torch.from_numpy(X.to_numpy(dtype=np.float32))
            with torch.no_grad():
                probs = torch.sigmoid(self.net((X - self.mean) / self.std).squeeze(1)).tolist()
        probs = iter(probs)
        results = []
        for f, row, warn in zip(films, rows, notes):
            p = None if row is None else next(probs)
            decision = ("-" if p is None else "HIT" if p >= self.limit
                        else "FLOP" if p <= 1 - self.limit else "BELİRSİZ")
            results.append((str(f.get("title", "")), p, decision, "; ".join(warn)))
        return results
