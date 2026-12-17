"""
SommelAI: snap a wine list, tell it what you like, get the best bottles on that list.

How the page works:
  0. Your wine taste: a short, clickable profile that is saved and reused every visit.
  1. The wines: a photo of the menu, or typed/pasted text. Claude reads it into a table.
  2. Tonight: what you're in the mood for, wine type, glass or bottle, price range, food.
  3. Results: recommender.py ranks the wines; cards.py shows them as wine glass cards.

Run it:  python -m streamlit run app.py
"""

import base64
import io
import json
from pathlib import Path

import anthropic
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from cards import cards_html
from recommender import Recommender

MODEL = "claude-haiku-5-5"   # cheapest model; switch to "claude-sonnet-5-5" if it misreads lists (costs more)
PROFILE_FILE = Path("profiles/taste_profile.json")   # where your saved taste lives (not on GitHub)

# Choices shown as clickable buttons
WINE_TYPES = ["Red", "White", "Rosé", "Sparkling", "Dessert"]
BODIES = ["Light", "Medium", "Full"]
SWEETNESS = ["Dry", "Off-dry", "Sweet"]
FLAVORS = ["Fruity", "Crisp", "Citrusy", "Floral", "Mineral", "Earthy",
           "Spicy", "Oaky", "Buttery", "Jammy", "Smoky", "Herbal"]

# Each flavor button becomes words the model understands (from the 130K reviews)
FLAVOR_WORDS = {
    "Fruity": "fruit fruity ripe", "Crisp": "crisp fresh bright", "Citrusy": "citrus lemon lime grapefruit",
    "Floral": "floral blossom violet", "Mineral": "mineral stone slate", "Earthy": "earthy earth mushroom",
    "Spicy": "spice spicy pepper", "Oaky": "oak oaky vanilla toast", "Buttery": "butter buttery cream",
    "Jammy": "jammy jam ripe", "Smoky": "smoke smoky", "Herbal": "herbal herb sage",
}
SWEETNESS_WORDS = {"Dry": "dry", "Off-dry": "sweetness", "Sweet": "sweet"}

st.set_page_config(page_title="SommelAI", page_icon="🍷")
st.title("🍷 SommelAI")
st.caption("Snap a wine list and get the bottles that fit your taste.")

# The API key lives in .streamlit/secrets.toml (never commit that file)
if "ANTHROPIC_API_KEY" not in st.secrets:
    st.error("Add your ANTHROPIC_API_KEY to .streamlit/secrets.toml to get started.")
    st.stop()
client = anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])


@st.cache_resource
def load_recommender():
    """Load the trained model once and reuse it for every visitor."""
    return Recommender()


rec = load_recommender()


# ---------------------------------------------------------------- saved taste profile
# Kept in two small functions so we can switch to per-person saving before deploying.
def load_profile():
    """Return the saved taste profile, or None if there isn't one yet."""
    if PROFILE_FILE.exists():
        return json.loads(PROFILE_FILE.read_text())
    return None


def save_profile(profile):
    PROFILE_FILE.parent.mkdir(exist_ok=True)
    PROFILE_FILE.write_text(json.dumps(profile, indent=2))


profile = load_profile()
saved = profile or {}

with st.expander("🍇 Your wine taste" + (" (saved)" if profile else ": set this up first"),
                 expanded=profile is None):
    st.write("Tell us what you usually like. We'll use it every time, unless you ask for something different.")
    with st.form("taste_form"):
        types = st.pills("What wine do you like?", WINE_TYPES, selection_mode="multi",
                         default=saved.get("types", []))
        body = st.pills("Body", BODIES, selection_mode="multi", default=saved.get("body", []))
        sweetness = st.pills("Sweetness", SWEETNESS, default=saved.get("sweetness"))
        likes = st.pills("Flavors you love", FLAVORS, selection_mode="multi", default=saved.get("likes", []))
        dislikes = st.pills("Flavors you'd rather avoid", FLAVORS, selection_mode="multi",
                            default=saved.get("dislikes", []))
        favorites = st.multiselect("Favorite grapes (optional)", sorted(rec.grape_names),
                                   default=saved.get("favorites", []))
        price = st.slider("Usual price for a bottle ($)", 10, 300,
                          tuple(saved.get("bottle_price", [30, 80])), step=5)
        if st.form_submit_button("Save my taste", type="primary"):
            save_profile({"types": types, "body": body, "sweetness": sweetness, "likes": likes,
                          "dislikes": dislikes, "favorites": favorites, "bottle_price": list(price)})
            st.rerun()


# ---------------------------------------------------------------- step 1: the wines
# A "tool" forces Claude to answer in a fixed structure we can load into a table.
WINE_TOOL = {
    "name": "record_wines",
    "description": "Record every wine on the wine list.",
    "input_schema": {
        "type": "object",
        "properties": {
            "wines": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Wine name as written, including the producer"},
                        "grape": {"type": ["string", "null"], "description": "Grape variety or blend, if listed or clearly implied by the name"},
                        "region": {"type": ["string", "null"], "description": "Region or country, if listed"},
                        "vintage": {"type": ["integer", "null"]},
                        "color": {"type": "string", "enum": ["red", "white", "rosé", "sparkling", "dessert", "unknown"]},
                        "price_glass": {"type": ["number", "null"], "description": "Price per glass, if listed"},
                        "price_bottle": {"type": ["number", "null"], "description": "Price per bottle, if listed"},
                    },
                    "required": ["name", "color"],
                },
            }
        },
        "required": ["wines"],
    },
}

RULES = (
    "Record every wine on it. Use section headings (e.g., 'Reds', 'Sparkling') to decide each wine's color; "
    "if a heading covers more than one color (e.g., 'White · Rosé'), decide from the wine itself. "
    "Only include prices, vintages and regions that are actually shown; use null when something isn't listed. "
    "Don't invent wines that aren't on the list."
)


def prepare_image(file_bytes: bytes) -> str:
    """Fix phone rotation, shrink to 1600px on the long edge (keeps cost low), return base64 JPEG."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB")
    img.thumbnail((1600, 1600))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode()


def ask_claude_for_wines(content) -> list:
    """Send a photo or text to Claude and get back a list of wines."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=4000,
        tools=[WINE_TOOL],
        tool_choice={"type": "tool", "name": "record_wines"},  # always answer with the tool
        messages=[{"role": "user", "content": content}],
    )
    return next(block.input["wines"] for block in response.content if block.type == "tool_use")


@st.cache_data(show_spinner=False)
def wines_from_photo(file_bytes: bytes) -> list:
    """Read a wine list photo (cached, so the same photo is only paid for once)."""
    return ask_claude_for_wines([
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                     "data": prepare_image(file_bytes)}},
        {"type": "text", "text": "This is a photo of a restaurant wine list. " + RULES},
    ])


@st.cache_data(show_spinner=False)
def wines_from_text(text: str) -> list:
    """Read wines that were typed or pasted (cached too)."""
    return ask_claude_for_wines([{"type": "text", "text":
        "Below is a wine list, or wines someone is choosing between, typed or pasted. " + RULES +
        " If no color is given, infer it from the grape or region when it's obvious; otherwise use 'unknown'."
        "\n\n" + text}])


st.subheader("1. What wines are you choosing from?")
photo_tab, text_tab = st.tabs(["📷 Photo of the menu", "✍️ Type or paste"])

with photo_tab:
    photo = st.file_uploader("Upload or take a photo of the wine list",
                             type=["jpg", "jpeg", "png", "webp"])
    if photo is not None:
        st.image(photo, width="stretch")
        if st.button("Read the wine list", type="primary", key="read_photo"):
            with st.spinner("Reading the wine list..."):
                try:
                    st.session_state["wines"] = wines_from_photo(photo.getvalue())
                except anthropic.APIError as e:
                    st.error(f"Claude couldn't read the list: {e}")

with text_tab:
    typed = st.text_area("Paste the wine list, or type the wines you're considering",
                         placeholder="e.g.\nKim Crawford Sauvignon Blanc $46\nCatena Malbec, Mendoza $13 glass / $52 bottle")
    if typed.strip() and st.button("Read these wines", type="primary", key="read_text"):
        with st.spinner("Reading your wines..."):
            try:
                st.session_state["wines"] = wines_from_text(typed.strip())
            except anthropic.APIError as e:
                st.error(f"Claude couldn't read the wines: {e}")

wines = st.session_state.get("wines")
if not wines:
    st.stop()   # nothing more to show until we have wines

with st.expander(f"Found {len(wines)} wines (tap to check them)"):
    st.dataframe(pd.DataFrame(wines), width="stretch", hide_index=True)


# ---------------------------------------------------------------- step 2: tonight
st.subheader("2. What are you looking for tonight?")
tonight = st.text_area("Anything different from your usual?",
                       placeholder="e.g. something light and crisp, or a big red to go with steak")
use_saved = st.toggle("Use my saved taste", value=profile is not None, disabled=profile is None,
                      help="Turn off to ignore your saved taste and go only by what you type tonight.")
types_tonight = st.pills("Wine type", WINE_TYPES, selection_mode="multi",
                         default=saved.get("types", []) if use_saved else [],
                         help="Leave empty to consider every type.")
how = st.segmented_control("Ordering by the", ["Glass", "Bottle"], default="Bottle") or "Bottle"

# Price range: asked every time, starting from your usual range
if how == "Bottle":
    low, high = st.slider("Price range per bottle ($)", 10, 300,
                          tuple(saved.get("bottle_price", [30, 80])), step=5, key="bottle_range")
else:
    low, high = st.slider("Price range per glass ($)", 5, 50, (8, 20), step=1, key="glass_range")

food = st.selectbox("What are you eating? (optional)", ["Not sure / nothing"] + rec.foods)

if st.button("Find my wine 🍷", type="primary"):
    # Combine tonight's words with the saved taste (unless it's turned off)
    taste_parts = [tonight]
    favorites, dislike_words, body = [], "", None
    if use_saved and profile:
        taste_parts += [FLAVOR_WORDS[f] for f in profile.get("likes", [])]
        if profile.get("sweetness"):
            taste_parts.append(SWEETNESS_WORDS[profile["sweetness"]])
        favorites = profile.get("favorites", [])
        dislike_words = " ".join(FLAVOR_WORDS[f] for f in profile.get("dislikes", []))
        body = [b.lower() for b in profile.get("body", [])] or None
    taste = " ".join(p for p in taste_parts if p).strip()

    picks = rec.recommend(
        wines, taste,
        color=[t.lower() for t in types_tonight] or None,
        price_field="price_glass" if how == "Glass" else "price_bottle",
        min_price=low, max_price=high,
        body=body,
        food=food if food in rec.foods else None,
        favorites=favorites, dislikes=dislike_words,
        n=5,
    )
    st.subheader("Your picks")
    st.html(cards_html(rec, picks, taste or "balanced fruit", price_unit=how.lower()))
