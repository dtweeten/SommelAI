"""
SommelAI recommender: matches a person's taste to the wines on a wine list.

How it works (in plain English):
  1. Training: read 130K wine reviews, score how important each word is to each
     review (TF-IDF), then average the reviews for each grape into a "taste profile".
  2. Food pairing: from X-Wines (1,007 wines with food pairings), work out how often
     each grape's wines are paired with each food (e.g. 80% of Cabernets list "Beef").
  3. Recommending: turn the person's taste words into the same kind of scores,
     compare them to each wine's grape profile (cosine similarity), add small
     bonuses if the wine's body and food pairing match, and rank the wines.

Train once (about a minute):   python recommender.py
Use it anywhere:               from recommender import Recommender
                               rec = Recommender()
                               rec.recommend(wine_list, "crisp citrus mineral")
"""

import ast
import re
import unicodedata
from difflib import get_close_matches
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
XWINES_FILE = ROOT / "data" / "x-wines-slim" / "XWines_Slim_1K_wines.csv"

MIN_REVIEWS = 100   # a grape needs this many reviews to get a taste profile
BODY_BONUS = 0.05   # how much a matching body adds to the score
BODY_LEVEL = {"light": 1, "medium": 2, "full": 3}
FOOD_BONUS = 0.05   # how much a perfect food pairing adds to the score
FAVORITE_BONUS = 0.03  # how much a favorite grape adds to the score
DISLIKE_WEIGHT = 0.3   # how strongly disliked flavors pull a wine's score down
CLOSE_ENOUGH = 0.8     # how similar a misspelling must be to count (0 to 1), e.g. "reisling" vs "riesling"
MIN_FOOD_WINES = 5  # a grape needs this many X-Wines wines to get food pairings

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
    "kabinett", "spätlese", "auslese", "bodied", "hint", "hints",
}


# ---------- Shared helpers ----------
def simplify(name):
    """Lowercase, trim, and drop accents, so "Albarino" matches "Albariño"."""
    text = unicodedata.normalize("NFKD", str(name).strip().lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def build_name_lookup(grape_names, grape_info):
    """Map every grape name AND its other names to a grape we have a profile for.
    e.g. "shiraz" -> "Shiraz", "tinta roriz" -> "Tempranillo" """
    lookup = {simplify(g): g for g in grape_names}
    for _, row in grape_info.iterrows():
        aliases = row["aliases"].split(";") if isinstance(row["aliases"], str) else []
        names = [row["grape"]] + aliases
        target = next((n for n in names if n in grape_names), None)
        if target:
            for n in names:
                lookup.setdefault(simplify(n), target)
    return lookup


def build_food_table(xwines_file, name_lookup):
    """For each grape, the share of its X-Wines wines paired with each food (0 to 1)."""
    wines = pd.read_csv(xwines_file)
    # These columns are stored as text that looks like a list, e.g. "['Beef', 'Lamb']"
    wines["Grapes"] = wines["Grapes"].apply(ast.literal_eval)
    wines["Harmonize"] = wines["Harmonize"].apply(ast.literal_eval)

    # One row per wine + grape + food
    pairs = wines.explode("Grapes").explode("Harmonize").dropna(subset=["Grapes", "Harmonize"])
    def to_grape(name):
        # Match the whole name, or one side of names like "Syrah/Shiraz"
        name = simplify(name)
        for option in [name] + name.split("/"):
            if simplify(option) in name_lookup:
                return name_lookup[simplify(option)]
        return None

    pairs["grape"] = pairs["Grapes"].map(to_grape)
    unmatched = pairs[pairs["grape"].isna()]["Grapes"].value_counts().head(10)
    if len(unmatched):
        print("Most common X-Wines grapes with no taste profile:", ", ".join(unmatched.index))
    pairs = pairs.dropna(subset=["grape"])

    # Share of each grape's wines that list each food
    wines_per_grape = pairs.groupby("grape")["WineID"].nunique()
    pair_counts = pairs.groupby(["grape", "Harmonize"])["WineID"].nunique().unstack(fill_value=0)
    food_table = pair_counts.div(wines_per_grape, axis=0)

    # Only keep grapes with enough wines to be reliable
    enough = wines_per_grape[wines_per_grape >= MIN_FOOD_WINES].index
    return food_table.loc[food_table.index.intersection(enough)]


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

    # Food pairings from X-Wines (skipped if the file isn't downloaded)
    food_table = None
    if Path(XWINES_FILE).exists():
        grape_info = pd.read_csv(REF_FOLDER / "grapes.csv")
        food_table = build_food_table(XWINES_FILE, build_name_lookup(grape_names, grape_info))
        print(f"Food pairings for {len(food_table)} grapes and {food_table.shape[1]} foods")
    else:
        print("X-Wines file not found, so no food pairings (run python get_xwines.py)")

    # Save only what the app needs (a few MB instead of the 50 MB reviews file)
    model_file = Path(model_file)
    model_file.parent.mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "grape_names": grape_names,
                 "grape_vectors": grape_vectors, "food_table": food_table},
                model_file, compress=3)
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
        self.food_table = model.get("food_table")
        # The foods the app can ask about, e.g. "Beef", "Shellfish"
        self.foods = [] if self.food_table is None else sorted(self.food_table.columns)
        self.food_lookup = {f.lower(): f for f in self.foods}

        # Reference tables: grape facts and region -> grape lookups
        self.grape_info = pd.read_csv(Path(ref_folder) / "grapes.csv")
        regions = pd.read_csv(Path(ref_folder) / "regions.csv")
        self.region_lookup = {simplify(r["region"]): r for _, r in regions.iterrows()}
        self.regions_longest_first = sorted(self.region_lookup, key=len, reverse=True)
        self.facts = self.grape_info.set_index("grape")
        self.body_lookup = dict(zip(self.grape_info["grape"],
                                    self.grape_info["body"].map(BODY_LEVEL)))

        # Map every grape name AND its other names to a grape we have a profile for
        self.name_lookup = build_name_lookup(self.grape_names, self.grape_info)

        # Let grapes share food data through their other names (e.g. Shiraz uses Syrah's)
        self.food_source = {}
        if self.food_table is not None:
            for _, row in self.grape_info.iterrows():
                aliases = row["aliases"].split(";") if isinstance(row["aliases"], str) else []
                names = [row["grape"]] + [a.strip() for a in aliases]
                source = next((n for n in names if n in self.food_table.index), None)
                if source:
                    for n in names:
                        self.food_source.setdefault(n, source)
            for g in self.food_table.index:
                self.food_source[g] = g

    # --- Working out each wine's grapes and color ---
    def to_profile(self, name):
        """Turn any grape name into one we have a profile for (or None).
        Close enough counts: "Reisling" -> Riesling, "1999 Savignon Blanc" -> Sauvignon Blanc."""
        key = " ".join(re.sub(r"\d+", " ", simplify(name)).split())   # drop vintages like 1999
        if not key:
            return None
        if key in self.name_lookup:
            return self.name_lookup[key]
        close = get_close_matches(key, self.name_lookup.keys(), n=1, cutoff=CLOSE_ENOUGH)
        return self.name_lookup[close[0]] if close else None

    def grape_in_name(self, name, allow_misspelling=False):
        """Find a grape written inside a wine's name, e.g. "Barefoot Riesling" -> Riesling."""
        text = " ".join(re.sub(r"\d+", " ", simplify(name)).split())
        if not text:
            return None
        # Exact grape names first, longest first ("sauvignon blanc" before "sauvignon")
        for key in sorted(self.name_lookup, key=len, reverse=True):
            if len(key) >= 3 and re.search(rf"\b{re.escape(key)}\b", text):
                return self.name_lookup[key]
        if not allow_misspelling:
            return None
        # Then close misspellings, checking 1-3 word chunks ("savignon blanc", "reisling")
        words = text.split()
        chunks = [" ".join(words[i:i + n]) for n in (3, 2, 1) for i in range(len(words) - n + 1)]
        for chunk in chunks:
            if len(chunk) >= 5:
                grape = self.to_profile(chunk)
                if grape:
                    return grape
        return None

    def find_region(self, *texts):
        """Find a known region in any of the texts, e.g. "Chianti Classico, Tuscany" -> Chianti Classico."""
        for text in texts:
            key = simplify(text or "")
            if not key:
                continue
            if key in self.region_lookup:
                return self.region_lookup[key]
            for name in self.regions_longest_first:
                if re.search(rf"\b{re.escape(name)}\b", key):
                    return self.region_lookup[name]
            close = get_close_matches(key, self.region_lookup.keys(), n=1, cutoff=0.85)
            if close:
                return self.region_lookup[close[0]]
        return None

    def wine_grapes(self, wine):
        """Work out a wine's grapes, trying in this order:
        1) the grape on the list  2) a grape written in the wine's name
        3) the region (e.g. Chianti -> Sangiovese)  4) a misspelled grape in the name."""
        if wine.get("grape"):
            whole = self.to_profile(wine["grape"])
            if whole:
                return [whole]
            parts = re.split(r",|/|&|\+|~| and ", wine["grape"])
            found = [g for g in (self.to_profile(p) for p in parts) if g]
            if found:
                return found
        in_name = self.grape_in_name(wine.get("name"))
        if in_name:
            return [in_name]
        r = self.find_region(wine.get("region"), wine.get("name"))
        if r is not None:
            return [g for g in (self.to_profile(p) for p in r["grapes"].split(";")) if g]
        misspelled = self.grape_in_name(wine.get("name"), allow_misspelling=True)
        return [misspelled] if misspelled else []

    def wine_color(self, wine, grapes):
        """Use the color on the list, then the region, then the grape.
        Colors: red, white, rosé, sparkling, dessert."""
        listed = str(wine.get("color") or "").strip().lower()
        if listed and listed != "unknown":
            return listed
        r = self.find_region(wine.get("region"), wine.get("name"))
        if r is not None:
            if "sparkling" in r["style"]:
                return "sparkling"
            if r["style"] in ("fortified", "sweet"):
                return "dessert"
            return r["color"]
        if grapes and grapes[0] in ("Port", "Sherry"):
            return "dessert"
        if grapes and grapes[0] in self.facts.index:
            return self.facts.loc[grapes[0], "color"]
        return None

    # --- Scoring ---
    def profile(self, grapes):
        """A blend's profile = the average of its grapes' profiles."""
        rows = [self.grape_names.index(g) for g in grapes]
        return self.grape_vectors[rows].mean(axis=0, keepdims=True)

    def body_bonus(self, grapes, wanted_body):
        """+5% if the body matches, 0 if one step off, -5% if opposite (light vs full).
        wanted_body can be one body ("light") or several (["light", "medium"]): the closest counts."""
        levels = [self.body_lookup[g] for g in grapes if g in self.body_lookup]
        if not wanted_body or not levels:
            return 0.0
        wanted = [wanted_body] if isinstance(wanted_body, str) else wanted_body
        wine_level = sum(levels) / len(levels)
        gap = min(abs(wine_level - BODY_LEVEL[w]) for w in wanted)
        return BODY_BONUS * (1 - gap)

    def food_row(self, grape):
        """This grape's food pairings (borrowing from another name if needed), or None."""
        source = self.food_source.get(grape)
        return None if source is None else self.food_table.loc[source]

    def food_bonus(self, grapes, food):
        """Up to +5%: how often these grapes' wines are paired with this food."""
        if not food or self.food_table is None:
            return 0.0
        rows = [self.food_row(g) for g in grapes]
        shares = [row[food] for row in rows if row is not None]
        return FOOD_BONUS * (sum(shares) / len(shares)) if shares else 0.0

    def recommend(self, wine_list, taste, color=None, max_price=None, body=None, food=None, n=5,
                  min_price=None, price_field="price_bottle", favorites=None, dislikes=None):
        """Rank the wines on a list for a person's taste. Returns the top n as a table.

        color:       one color ("red") or several (["red", "rosé"])
        min/max_price and price_field: price range, on "price_bottle" or "price_glass"
        body:        "light"/"medium"/"full", or a list of them
        food:        one of rec.foods, e.g. "Beef"
        favorites:   favorite grapes, e.g. ["Pinot Noir"] (small bonus)
        dislikes:    flavor words to avoid, e.g. "oak butter" (pulls scores down)
        """
        if not taste or not taste.strip():
            taste = "balanced fruit"   # nothing to go on, so aim for a crowd-pleaser
        taste_vector = self.vectorizer.transform([taste])
        dislike_vector = self.vectorizer.transform([dislikes]) if dislikes else None

        colors = [color] if isinstance(color, str) else (color or [])
        colors = [c.lower() for c in colors]
        favorite_grapes = {self.to_profile(f) for f in (favorites or [])} - {None}

        # Food must be one of the X-Wines foods (see rec.foods), any capitalization
        if food:
            matched = self.food_lookup.get(food.strip().lower())
            if not matched:
                print(f"Unknown food '{food}', so it was ignored. Options: {', '.join(self.foods)}")
            food = matched

        results = []
        for wine in wine_list:
            grapes = self.wine_grapes(wine)
            this_color = self.wine_color(wine, grapes)

            # Hard filters: wrong color, or outside the price range = out
            if colors and this_color not in colors:
                continue
            price = wine.get(price_field)
            other_field = "price_glass" if price_field == "price_bottle" else "price_bottle"
            if price is None:
                # No price this way: skip it if it's clearly sold the other way
                # (e.g. bottle-only wine when ordering by the glass). Unpriced wines stay in.
                if wine.get(other_field) is not None:
                    continue
            else:
                if min_price and price < min_price:
                    continue
                if max_price and price > max_price:
                    continue
            if not grapes:
                print("Skipped (couldn't tell the grape):", wine.get("name"))
                continue

            profile = self.profile(grapes)
            taste_match = float(cosine_similarity(taste_vector, profile)[0][0])
            b_bonus = self.body_bonus(grapes, body)
            f_bonus = self.food_bonus(grapes, food)
            fav_bonus = FAVORITE_BONUS if favorite_grapes & set(grapes) else 0.0
            penalty = 0.0
            if dislike_vector is not None:
                penalty = DISLIKE_WEIGHT * float(cosine_similarity(dislike_vector, profile)[0][0])

            results.append({"wine": wine.get("name"), "grapes": " / ".join(grapes),
                            "grape_list": grapes, "color": this_color, "price": price,
                            "taste": round(taste_match, 3), "body_bonus": round(b_bonus, 3),
                            "food_bonus": round(f_bonus, 3), "favorite_bonus": round(fav_bonus, 3),
                            "dislike_penalty": round(penalty, 3),
                            "score": round(taste_match + b_bonus + f_bonus + fav_bonus - penalty, 3)})

        if not results:
            return pd.DataFrame()

        picks = (pd.DataFrame(results)
                 .sort_values("score", ascending=False)
                 .head(n)
                 .reset_index(drop=True))

        # Match % : 100% = as good as the best grape in the whole database for this taste
        best_possible = cosine_similarity(taste_vector, self.grape_vectors).max()
        best_possible += (BODY_BONUS if body else 0) + (FOOD_BONUS if food else 0)
        best_possible += FAVORITE_BONUS if favorite_grapes else 0
        best_possible = max(best_possible, 1e-6)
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
        row = None if self.food_table is None else self.food_row(grapes[0])
        if row is not None:
            # Foods this grape pairs with MORE than the average grape (not just "Beef" for every red)
            standout = (row - self.food_table.mean()).sort_values(ascending=False)
            top_foods = [f for f in standout.index[:3] if row[f] > 0]
            if top_foods:
                reasons.append(("Great with", ", ".join(top_foods)))
        return reasons


if __name__ == "__main__":
    train_model()
