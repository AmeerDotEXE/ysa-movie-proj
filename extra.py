import ast
import pandas as pd

base = pd.read_csv("movies_filtered.csv")

# studios and countries from format 1 (use your filename)
full = pd.read_csv("TMDB_movie_dataset_v11.csv",
                   usecols=["id", "production_companies", "production_countries"])
base = base.merge(full.drop_duplicates("id"), on="id", how="left")

def parse(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None

# director and top 3 actors
cr = pd.read_csv("credits.csv")
cr = cr[cr.id.isin(base.id)].drop_duplicates("id").copy()
cr["director"] = cr.crew.apply(lambda t: "|".join(
    p["name"] for p in parse(t) or [] if p["job"] == "Director"))
cr["actors"] = cr.cast.apply(lambda t: "|".join(
    p["name"] for p in (parse(t) or [])[:3]))
base = base.merge(cr[["id", "director", "actors"]], on="id", how="left")

# film series (collection)
md = pd.read_csv("movies_metadata.csv", low_memory=False)
md["id"] = pd.to_numeric(md.id, errors="coerce")

def collection_name(t):
    value = parse(t) if isinstance(t, str) else None
    return value.get("name") if isinstance(value, dict) else None

md["collection"] = md.belongs_to_collection.apply(collection_name)
base = base.merge(md[["id", "collection"]].dropna(subset=["id"]).drop_duplicates("id"),
                  on="id", how="left")

base.to_csv("movies_extra.csv", index=False)
print(len(base), "films,", base.director.notna().sum(), "with credits")