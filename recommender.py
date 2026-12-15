"""
SommelAI recommender: matches a person's taste to the wines on a wine list.

How it works (in plain English):
  1. Training: read 130K wine reviews, score how important each word is to each
     review (TF-IDF), then average the reviews for each grape into a "taste profile".
  2. Recommending: turn the person's taste words into the same kind of scores,
     compare them to each wine's grape profile (cosine similarity), add a small
     bonus if the wine's body matches, and rank the wines.

Train once (about a minute):   python recommender.py
Use it anywhere:               from recommender import Recommender
                               rec = Recommender()
                               rec.recommend(wine_list, "crisp citrus mineral")
"""

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Settings ----------
ROOT = Path(__file__).parent
DATA_FILE = ROOT / "data" / "winemag-data-130k-v2.csv"
REF_FOLDER = ROOT / "reference"
MODEL_FILE = ROOT / "models" / "sommelai_model.joblib"

MIN_REVIEWS = 100   # a grape needs this many reviews to get a taste profile
BODY_BONUS = 0.05   # how much a matching body adds to the score
BODY_LEVEL = {"light": 1, "medium": 2, "full": 3}

# Real taste words that also appear in place names (e.g. "Dry Creek", "Chalk Hill"), so keep them
KEEP_WORDS = {
    "dry", "sweet", "red", "white", "green", "black", "oak", "sparkling", "rose", "rosé",
    "orange", "cherry", "apple", "pear", "peach", "plum", "lemon", "lime", "honey",
    "pepper", "spice", "mint", "sage", "cedar", "chalk", "chalky", "stone", "slate",
    "flint", "granite", "rock", "smoke", "earth", "violet", "tobacco", "leather", "old",
}

# Filler words, nicknames, and label terms that don't describe taste
EXTRA_SKIP = {
    "wine", "wines", "flavors", "aromas", "palate", "finish", "drink", "nose",
    "notes", "shows", "offers", "bottling", "made", "vineyard", "cab", "cabs", "cabernets",
    "pinots", "rieslings", "sb", "sauv", "blancs", "zin", "zins", "chard",
    "kabinett", "spätlese", "auslese",
}


# ---------- Training (run once) ----------
def train_model(data_file=DATA_FILE, model_file=MODEL_FILE):
    """Build grape taste profiles from the reviews and save them to a file."""
    print("Loading reviews...")
    df = pd.read_csv(data_file, index_col=0)
    df = df.dropna(subset=["country", "province", "variety", "description"])
    df = df.drop_duplicates(subset=["description"])

    # Keep grapes with enough reviews to build a reliable profile
    counts = df["variety"].value_counts()
    common_grapes = counts[counts >= MIN_REVIEWS].index
    reviews = df[df["variety"].isin(common_grapes)].reset_index(drop=True)
    print(f"{len(reviews):,} reviews across {len(common_grapes)} grapes")

    # Skip every word from grape and place names, except real taste words
    name_words = set()
    for col in ["variety", "country", "province", "region_1", "region_2"]:
        for value in df[col].dropna().unique():
            name_words.update(re.findall(r"[^\W\d_]+", value.lower()))
    skip_words = list(ENGLISH_STOP_WORDS | (name_words - KEEP_WORDS) | EXTRA_SKIP)

    # TF-IDF: score how important each word is in each review
    print("Scoring words...")
    vectorizer = TfidfVectorizer(
        stop_words=skip_words,
        token_pattern=r"(?u)\b[^\W\d_]{3,}\b",  # letters only (no years), 3+ letters long
        min_df=20,          # ignore words used in fewer than 20 reviews
        max_df=0.5,         # ignore words used in more than half of reviews
        max_features=5000,  # keep the 5,000 most useful words
    )
    review_vectors = vectorizer.fit_transform(reviews["description"])

    # Each grape's profile = the average of all its reviews
    grape_names = sorted(common_grapes)
    grape_vectors = np.vstack([
        np.asarray(review_vectors[(reviews["variety"] == g).values].mean(axis=0))
        for g in grape_names
    ]).astype(np.float32)

    # Save only what the app needs (a few MB instead of the 50 MB reviews file)
    model_file = Path(model_file)
    model_file.parent.mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "grape_names": grape_names,
                 "grape_vectors": grape_vectors}, model_file, compress=3)
    print(f"Saved model to {model_file} ({model_file.stat().st_size / 1e6:.1f} MB)")


# ---------- Recommending (used by the app) ----------
class Recommender:
    """Loads the saved model and ranks wine lists against a person's taste."""

    def __init__(self, model_file=MODEL_FILE, ref_folder=REF_FOLDER):
        model = joblib.load(model_file)
        self.vectorizer = model["vectorizer"]
        self.grape_names = model["grape_names"]
        self.grape_vectors = model["grape_vectors"]
        self.words = self.vectorizer.get_feature_names_out()

        # Reference tables: grape facts and region -> grape lookups
        self.grape_info = pd.read_csv(Path(ref_folder) / "grapes.csv")
        regions = pd.read_csv(Path(ref_folder) / "regions.csv")
        self.region_lookup = {r["region"].lower(): r for _, r in regions.iterrows()}
        self.facts = self.grape_info.set_index("grape")
        self.body_lookup = dict(zip(self.grape_info["grape"],
                                    self.grape_info["body"].map(BODY_LEVEL)))

        # Map every grape name AND its other names to a grape we have a profile for
        # e.g. "shiraz" -> "Shiraz", "tinta roriz" -> "Tempranillo"
        self.name_lookup = {g.lower(): g for g in self.grape_names}
        for _, row in self.grape_info.iterrows():
            aliases = row["aliases"].split(";") if isinstance(row["aliases"], str) else []
            names = [row["grape"]] + aliases
            target = next((n for n in names if n in self.grape_names), None)
            if target:
                for n in names:
                    self.name_lookup.setdefault(n.strip().lower(), target)

    # --- Working out each wine's grapes and color ---
    def to_profile(self, name):
        """Turn any grape name into one we have a profile for (or None)."""
        return self.name_lookup.get(str(name).strip().lower())

    def wine_grapes(self, wine):
        """Find a wine's grapes from the list, or from its region if no grape is listed."""
        if wine.get("grape"):
            whole = self.to_profile(wine["grape"])
            if whole:
                return [whole]
            parts = re.split(r",|/|&| and ", wine["grape"])
            found = [g for g in (self.to_profile(p) for p in parts) if g]
            if found:
                return found
        if wine.get("region"):
            r = self.region_lookup.get(wine["region"].strip().lower())
            if r is not None:
                return [g for g in (self.to_profile(p) for p in r["grapes"].split(";")) if g]
        return []

    def wine_color(self, wine, grapes):
        """Use the color on the list, then the region, then the grape."""
        if wine.get("color"):
            return wine["color"].lower()
        r = self.region_lookup.get(str(wine.get("region", "")).strip().lower())
        if r is not None:
            return "sparkling" if "sparkling" in r["style"] else r["color"]
        if grapes and grapes[0] in self.facts.index:
            return self.facts.loc[grapes[0], "color"]
        return None

    # --- Scoring ---
    def profile(self, grapes):
        """A blend's profile = the average of its grapes' profiles."""
        rows = [self.grape_names.index(g) for g in grapes]
        return self.grape_vectors[rows].mean(axis=0, keepdims=True)

    def body_bonus(self, grapes, wanted_body):
        """+5% if the body matches, 0 if one step off, -5% if opposite (light vs full)."""
        levels = [self.body_lookup[g] for g in grapes if g in self.body_lookup]
        if not wanted_body or not levels:
            return 0.0
        gap = abs(sum(levels) / len(levels) - BODY_LEVEL[wanted_body])
        return BODY_BONUS * (1 - gap)

    def recommend(self, wine_list, taste, color=None, max_price=None, body=None, n=5):
        """Rank the wines on a list for a person's taste. Returns the top n as a table."""
        taste_vector = self.vectorizer.transform([taste])
        results = []
        for wine in wine_list:
            grapes = self.wine_grapes(wine)
            this_color = self.wine_color(wine, grapes)

            # Hard filters: wrong color or over budget = out
            if color and this_color != color:
                continue
            price = wine.get("price_bottle")
            if max_price and price and price > max_price:
                continue
            if not grapes:
                print("Skipped (couldn't tell the grape):", wine.get("name"))
                continue

            taste_match = float(cosine_similarity(taste_vector, self.profile(grapes))[0][0])
            bonus = self.body_bonus(grapes, body)
            results.append({"wine": wine.get("name"), "grapes": " / ".join(grapes),
                            "grape_list": grapes, "color": this_color, "price": price,
                            "taste": round(taste_match, 3), "body_bonus": round(bonus, 3),
                            "score": round(taste_match + bonus, 3)})

        if not results:
            return pd.DataFrame()

        picks = (pd.DataFrame(results)
                 .sort_values("score", ascending=False)
                 .head(n)
                 .reset_index(drop=True))

        # Match % : 100% = as good as the best grape in the whole database for this taste
        best_possible = cosine_similarity(taste_vector, self.grape_vectors).max()
        best_possible += BODY_BONUS if body else 0
        picks["percent"] = (100 * picks["score"] / best_possible).round().clip(0, 100).astype(int)
        return picks

    # --- Explaining ---
    def top_words(self, grape, n=4):
        """The words this grape uses MORE than the average grape."""
        row = self.grape_vectors[self.grape_names.index(grape)] - self.grape_vectors.mean(axis=0)
        return [self.words[i] for i in row.argsort()[::-1][:n]]

    def why(self, taste, grapes):
        """Short reasons for a pick: shared taste words, what the grape is known for, its style."""
        taste_scores = self.vectorizer.transform([taste]).toarray()[0]
        overlap = taste_scores * self.profile(grapes)[0]
        shared = [self.words[i] for i in overlap.argsort()[::-1][:3] if overlap[i] > 0]

        reasons = []
        if shared:
            reasons.append(("Matches your taste for", ", ".join(shared)))
        reasons.append((f"{grapes[0]} is known for", ", ".join(self.top_words(grapes[0]))))
        if grapes[0] in self.facts.index:
            f = self.facts.loc[grapes[0]]
            reasons.append(("Style", f"{f['body']} body, {f['acidity']} acidity, {f['sweetness']}"))
        return reasons


if __name__ == "__main__":
    train_model()
