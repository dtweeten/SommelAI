"""
SommelAI: snap a wine list, tell it what you like, get the best bottles on that list.

How the page works:
  0. Your wine taste: a short, clickable profile, saved in the page link (bookmark it to keep it).
  1. The wines: a photo of the menu, or typed/pasted text. Claude reads it into a table.
  2. Chat with the sommelier (the agent): Claude talks with you, understands what you mean,
     and calls YOUR model (recommender.py) as a tool to rank the wines. It explains the picks,
     and cards.py shows them as wine glass cards. Say "cheaper" or "something red" to adjust.

Run it:  python -m streamlit run app.py
"""

import base64
import io
import json

import anthropic
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from cards import cards_html
from recommender import Recommender

MODEL = "claude-haiku-5-5"   # cheapest model; switch to "claude-sonnet-5-5" if it misreads lists (costs more)
MAX_CLAUDE_CALLS = 25        # per visitor, so a public link can't run up the API bill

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

st.set_page_config(page_title="SommelAI", page_icon="🍷")
st.title("🍷 SommelAI")
st.caption("Snap a wine list and get the bottles that fit your taste.")

# The API key lives in .streamlit/secrets.toml (never commit that file)
if "ANTHROPIC_API_KEY" not in st.secrets:
    st.error("Add your ANTHROPIC_API_KEY to .streamlit/secrets.toml to get started.")
    st.stop()
client = anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])

# Optional passcode: add APP_PASSCODE to the secrets to require one (share it with people you invite)
if st.secrets.get("APP_PASSCODE") and not st.session_state.get("unlocked"):
    code = st.text_input("Enter the passcode to try SommelAI", type="password")
    if code and code == st.secrets["APP_PASSCODE"]:
        st.session_state["unlocked"] = True
        st.rerun()
    if code:
        st.error("That passcode isn't right.")
    st.stop()


class OutOfCalls(Exception):
    """Raised when this visitor has used up their Claude calls."""


def count_call():
    """Count one Claude call for this visitor, or stop if they've hit the limit."""
    used = st.session_state.get("claude_calls", 0)
    if used >= MAX_CLAUDE_CALLS:
        raise OutOfCalls()
    st.session_state["claude_calls"] = used + 1


OUT_OF_CALLS_MESSAGE = ("You've reached this demo's limit for one visit. Thanks for trying SommelAI! "
                        "Come back later to keep going.")


@st.cache_resource
def load_recommender():
    """Load the trained model once and reuse it for every visitor."""
    return Recommender()


rec = load_recommender()


# ---------------------------------------------------------------- saved taste profile
# Your taste is saved inside the page link (?taste=...), so each person keeps their own,
# with no accounts and nothing stored on the server. Bookmark the link to keep it.
def load_profile():
    """Read the taste profile from the link, or None if there isn't one (or it's broken)."""
    code = st.query_params.get("taste")
    if not code:
        return None
    try:
        raw = json.loads(base64.urlsafe_b64decode(code.encode()).decode())
    except Exception:
        return None
    # Only keep values the app knows, in case a link was edited by hand
    price = raw.get("bottle_price", [30, 80])
    valid_price = (isinstance(price, list) and len(price) == 2
                   and all(isinstance(p, (int, float)) and 10 <= p <= 300 for p in price))
    return {
        "types": [t for t in raw.get("types", []) if t in WINE_TYPES],
        "body": [b for b in raw.get("body", []) if b in BODIES],
        "sweetness": raw.get("sweetness") if raw.get("sweetness") in SWEETNESS else None,
        "likes": [f for f in raw.get("likes", []) if f in FLAVORS],
        "dislikes": [f for f in raw.get("dislikes", []) if f in FLAVORS],
        "favorites": [g for g in raw.get("favorites", []) if g in rec.grape_names],
        "bottle_price": price if valid_price else [30, 80],
    }


def save_profile(profile):
    """Put the taste profile into the page link."""
    text = json.dumps(profile, separators=(",", ":"))
    st.query_params["taste"] = base64.urlsafe_b64encode(text.encode()).decode()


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
            st.session_state["just_saved"] = True
            st.rerun()

if st.session_state.pop("just_saved", False):
    st.success("Saved! Bookmark this page (or add it to your Home Screen) to keep your taste for next time.")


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
    "Use standard spellings for grapes and regions (e.g., 'Reisling' -> 'Riesling', 'Savignon Blanc' -> 'Sauvignon Blanc'). "
    "If the grape isn't written but is clearly implied by a well-known wine or region name, fill it in. "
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
    count_call()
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
                    st.session_state.pop("chat", None)   # new list = new conversation
                    st.session_state.pop("starter", None)
                except OutOfCalls:
                    st.warning(OUT_OF_CALLS_MESSAGE)
                except anthropic.APIError as e:
                    st.error(f"Claude couldn't read the list: {e}")

with text_tab:
    typed = st.text_area("Paste the wine list, or type the wines you're considering",
                         placeholder="e.g.\nKim Crawford Sauvignon Blanc $46\nCatena Malbec, Mendoza $13 glass / $52 bottle")
    if typed.strip() and st.button("Read these wines", type="primary", key="read_text"):
        with st.spinner("Reading your wines..."):
            try:
                st.session_state["wines"] = wines_from_text(typed.strip())
                st.session_state.pop("chat", None)   # new list = new conversation
                st.session_state.pop("starter", None)
            except OutOfCalls:
                st.warning(OUT_OF_CALLS_MESSAGE)
            except anthropic.APIError as e:
                st.error(f"Claude couldn't read the wines: {e}")

wines = st.session_state.get("wines")
if not wines:
    st.stop()   # nothing more to show until we have wines

with st.expander(f"Found {len(wines)} wines (tap to check them)"):
    st.dataframe(pd.DataFrame(wines), width="stretch", hide_index=True)


# ---------------------------------------------------------------- step 2: chat with the sommelier
# How the agent works:
#   1. We send Claude the conversation, the wine list, your saved taste, and two "tools" it may use.
#   2. When Claude wants wines ranked, it asks us to run recommend_wines. We run YOUR model
#      and send the results back. Claude then explains those picks in plain language.
#   3. Claude decides when to ask a question, when to recommend, and when to re-rank.

TOOLS = [
    {
        "name": "recommend_wines",
        "description": "Rank the wines on the person's list using the SommelAI recommender model. "
                       "Always use this to choose wines; never pick wines yourself. "
                       "Only fill a field if the person said it or clearly implied it.",
        "input_schema": {
            "type": "object",
            "properties": {
                "taste_words": {"type": "string", "description": "Flavors they want, in wine-review words, e.g. 'crisp citrus mineral'"},
                "avoid_words": {"type": "string", "description": "Flavors to avoid, e.g. 'oak butter'"},
                "types": {"type": "array", "items": {"type": "string", "enum": ["red", "white", "rosé", "sparkling", "dessert"]}},
                "body": {"type": "array", "items": {"type": "string", "enum": ["light", "medium", "full"]}},
                "sweetness": {"type": "string", "enum": ["dry", "off-dry", "sweet"]},
                "food": {"type": "string", "enum": rec.foods or ["none"], "description": "Closest food category, if they mention food"},
                "ordering": {"type": "string", "enum": ["glass", "bottle"]},
                "min_price": {"type": "number"},
                "max_price": {"type": "number"},
                "grapes": {"type": "array", "items": {"type": "string"}, "description": "Grapes or wines they ask for or love"},
                "use_saved_taste": {"type": "boolean", "description": "False if they want something different from their usual"},
                "how_many": {"type": "integer", "minimum": 1, "maximum": 5},
            },
        },
    },
    {
        "name": "describe_grape",
        "description": "Look up what a grape tastes like and what it goes with, from the model's data.",
        "input_schema": {"type": "object", "properties": {"grape": {"type": "string"}}, "required": ["grape"]},
    },
]


def rank_with_fallbacks(args):
    """Run the recommender with Claude's settings. If nothing fits, loosen one thing at a time."""
    use_saved = args.get("use_saved_taste", True) and profile is not None
    taste_parts = [args.get("taste_words", "")]
    favorites = list(args.get("grapes", []))
    dislikes = args.get("avoid_words", "")
    body = args.get("body") or None
    sweetness = args.get("sweetness")
    types = args.get("types") or None
    if use_saved:
        taste_parts += [FLAVOR_WORDS[f] for f in profile.get("likes", [])]
        favorites += profile.get("favorites", [])
        dislikes += " " + " ".join(FLAVOR_WORDS[f] for f in profile.get("dislikes", []))
        body = body or [b.lower() for b in profile.get("body", [])] or None
        sweetness = sweetness or (profile.get("sweetness") or "").lower() or None
        types = types or [t.lower() for t in profile.get("types", [])] or None
    if sweetness:
        taste_parts.append({"dry": "dry", "off-dry": "sweetness", "sweet": "sweet"}[sweetness])
    taste = " ".join(p for p in taste_parts if p).strip() or "balanced fruit"

    ordering = args.get("ordering", "bottle")
    low, high = args.get("min_price"), args.get("max_price")
    if low is None and high is None and use_saved and ordering == "bottle":
        low, high = profile.get("bottle_price", [None, None])   # their usual range
    other = "bottle" if ordering == "glass" else "glass"
    attempts = [
        ("", types, low, high, ordering),
        ("Price stretched a little (about 20%) because nothing fit exactly.", types,
         low * 0.8 if low else None, high * 1.2 if high else None, ordering),
        ("Wine type loosened because nothing of that type fit.", None,
         low * 0.8 if low else None, high * 1.2 if high else None, ordering),
        ("Price limit dropped because nothing fit the range.", None, None, None, ordering),
        (f"Nothing is sold by the {ordering}, so these are by the {other}.", types, None, None, other),
    ]
    for note, try_types, try_low, try_high, try_ordering in attempts:
        picks = rec.recommend(
            wines, taste, color=try_types,
            price_field="price_glass" if try_ordering == "glass" else "price_bottle",
            min_price=try_low, max_price=try_high, body=body,
            food=args.get("food"), favorites=favorites, dislikes=dislikes.strip(),
            n=args.get("how_many", 3),
        )
        if not picks.empty:
            return picks, note, try_ordering, taste
    return picks, "No wines on the list could be matched.", ordering, taste


def run_tool(name, args):
    """Run the tool Claude asked for. Returns (text for Claude, cards HTML to show or None)."""
    if name == "describe_grape":
        grape = rec.to_profile(args.get("grape", ""))
        if not grape:
            return "That grape isn't in the model's data.", None
        reasons = rec.why("", [grape])
        return json.dumps({"grape": grape, **{label: text for label, text in reasons}}), None

    picks, note, ordering, taste = rank_with_fallbacks(args)
    if picks.empty:
        return json.dumps({"picks": [], "note": note}), None
    results = [{"rank": i + 1, "wine": p["wine"], "grapes": p["grapes"], "color": p["color"],
                "price": None if pd.isna(p["price"]) else f"${p['price']:.0f} {ordering}",
                "match_percent": int(p["percent"]),
                "reasons": {label: text for label, text in rec.why(taste, p["grape_list"])}}
               for i, p in picks.iterrows()]
    return (json.dumps({"picks": results, "note": note or None}),
            cards_html(rec, picks, taste, price_unit=ordering))


def system_prompt():
    """Everything Claude needs to know: its role, the rules, the wine list, and the saved taste."""
    wine_lines = "\n".join(
        f"- {w.get('name')} | grape: {w.get('grape')} | region: {w.get('region')} | color: {w.get('color')} | "
        f"glass: {w.get('price_glass')} | bottle: {w.get('price_bottle')}" for w in wines)
    taste = json.dumps(profile) if profile else "None saved yet."
    return f"""You are SommelAI, a warm, down-to-earth sommelier helping someone choose a wine from the list below.

How to help:
- Understand what they mean, including nuance: "not too heavy" means light or medium body; "something my wife will like, she likes sweet" means off-dry or sweet; "fancier" means a higher price; "under 15 a glass" means ordering by the glass with a max price of 15.
- If one important thing is missing and it really changes the answer, ask ONE short question. Otherwise recommend right away.
- To choose wines, ALWAYS call recommend_wines. Never pick or rank wines yourself, and never suggest wines that aren't on the list.
- Their saved taste is the default. Set use_saved_taste to false if they want something different from their usual.
- After the tool runs, explain each pick in one or two short sentences: why it fits what they asked for, plus its price. If the tool's note says something was loosened, say so briefly.
- Wine glass cards with match percentages appear under your message automatically, so don't list percentages.
- If they ask to adjust ("cheaper", "something red instead"), call recommend_wines again with the change.
- Keep replies short and friendly; they're reading on a phone at a restaurant.

The wine list:
{wine_lines}

Their saved taste profile: {taste}"""


def ask_claude(api_messages):
    """One request to Claude with the conversation so far."""
    count_call()
    return client.messages.create(model=MODEL, max_tokens=800, system=system_prompt(),
                                  tools=TOOLS, messages=api_messages)


def chat_turn(user_text):
    """Handle one message from the person: let Claude talk and use tools until it has an answer."""
    chat = st.session_state["chat"]
    before = len(chat["api"])   # so we can undo a half-finished turn if something fails
    try:
        _talk(chat, user_text)
    except Exception:
        del chat["api"][before:]
        raise


def _talk(chat, user_text):
    chat["api"].append({"role": "user", "content": user_text})
    chat["shown"].append({"role": "user", "text": user_text})
    cards = None
    for _ in range(5):   # safety limit on tool calls per message
        response = ask_claude(chat["api"])
        chat["api"].append({"role": "assistant",
                            "content": [b.model_dump(exclude_none=True) for b in response.content]})
        if response.stop_reason != "tool_use":
            break
        results = []
        for block in response.content:
            if block.type == "tool_use":
                text, html = run_tool(block.name, block.input)
                cards = html or cards
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": text})
        chat["api"].append({"role": "user", "content": results})
    reply = " ".join(b.text for b in response.content if b.type == "text").strip()
    chat["shown"].append({"role": "assistant", "text": reply or "Here are my picks.", "cards": cards})


st.subheader("2. Chat with your sommelier")
if "chat" not in st.session_state:
    greeting = (f"I've got the {len(wines)} wines from your list. What are you in the mood for tonight? "
                "Tell me what you're eating, your budget, or anything you love or want to avoid.")
    st.session_state["chat"] = {"api": [], "shown": [{"role": "assistant", "text": greeting}]}

for message in st.session_state["chat"]["shown"]:
    with st.chat_message(message["role"], avatar="🍷" if message["role"] == "assistant" else None):
        st.markdown(message["text"])
        if message.get("cards"):
            st.html(message["cards"])

# Quick starters, shown before the first message
starter = None
if not st.session_state["chat"]["api"]:
    starter = st.pills("Or tap one:", ["Surprise me", "Something light under $50",
                                       "Pairs with steak", "A glass of something crisp"], key="starter")

typed_message = st.chat_input("Ask your sommelier...")
user_text = typed_message or starter
if user_text:
    with st.spinner("Thinking..."):
        try:
            chat_turn(user_text)
        except OutOfCalls:
            st.session_state["chat"]["shown"].pop()
            st.session_state["chat"]["shown"].append({"role": "assistant", "text": OUT_OF_CALLS_MESSAGE})
        except anthropic.APIError as e:
            st.session_state["chat"]["shown"].pop()   # remove the message that didn't get an answer
            st.session_state["chat"]["shown"].append(
                {"role": "assistant", "text": f"Sorry, I couldn't reach Claude just now ({e.__class__.__name__}). Try again in a moment."})
    st.rerun()

if st.session_state["chat"]["api"] and st.button("Start over"):
    st.session_state.pop("chat", None)
    st.session_state.pop("starter", None)
    st.rerun()
