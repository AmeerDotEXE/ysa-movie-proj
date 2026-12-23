import numpy as np
import pandas as pd
from tools import split

df = pd.read_csv("movies_extra.csv")
df["date"] = pd.to_datetime(df.release_date, errors="coerce")
df = df[df.date.between("1970-01-01", "2025-12-31") & (df.budget >= 10_000) & (df.revenue >= 10_000)
        & df.runtime.between(60, 240) & df.genres.notna()]
df = df[~df.duplicated("id") & ~df.duplicated(["title", "release_date"])].copy()

# Labels: bottom third = flop, top third = hit, middle = not used for training
low, high = df.revenue.quantile([1/3, 2/3])
df["label"] = np.select([df.revenue <= low, df.revenue >= high], ["flop", "hit"], "middle")

# Fixed split (same for every model): 15% of hits and flops are kept for the final test
df["split"] = "unused"
used = df.index[df.label != "middle"]
train, test = split(used.to_numpy(), (df.label == "hit").astype(int).reindex(range(df.index.max() + 1), fill_value=0).to_numpy(), 0.15, 42)
df.loc[train, "split"] = "train"
df.loc[test, "split"] = "test"

df.drop(columns="date").to_csv("movies_model.csv", index=False)
print(f"flop <= ${low:,.0f}   hit >= ${high:,.0f}")
print(pd.crosstab(df.label, df.split, margins=True))
