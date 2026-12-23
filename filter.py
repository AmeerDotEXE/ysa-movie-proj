import pandas as pd

cols = ["id", "title", "release_date", "budget", "revenue", "runtime",
        "genres", "original_language", "status", "adult", "keywords"]
df = pd.read_csv("TMDB_movie_dataset_v11.csv", usecols=cols)  # use your filename

df = df[(df.status == "Released") & (df.adult.astype(str) == "False")
        & (df.budget > 0) & (df.revenue > 0) & (df.runtime > 0)]

df.drop(columns=["status", "adult"]).to_csv("movies_filtered.csv", index=False)
print(len(df), "films saved")