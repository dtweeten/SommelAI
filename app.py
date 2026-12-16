"""
SommelAI: snap a wine list, chat about your taste, get a recommendation.

Step 2 (this version): read a photo of a wine list into a structured table.
Coming next: sommelier chat for preferences (Step 3), then the recommender
(recommender.py) ranks the wines and Claude explains the top picks (Step 4).
"""

import base64
import io

import anthropic
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

MODEL = "claude-haiku-5-5"   # cheapest model; switch to "claude-sonnet-5-5" if it misreads lists (costs more)

st.set_page_config(page_title="SommelAI", page_icon="🍷")
st.title("🍷 SommelAI")
st.caption("Snap a wine list and get a recommendation that fits your taste.")

# The API key lives in .streamlit/secrets.toml (never commit that file)
if "ANTHROPIC_API_KEY" not in st.secrets:
    st.error("Add your ANTHROPIC_API_KEY to .streamlit/secrets.toml to get started.")
    st.stop()
client = anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])


# ---------------------------------------------------------------- reading the wine list
# A "tool" forces Claude to answer in a fixed structure we can load into a table.
WINE_TOOL = {
    "name": "record_wines",
    "description": "Record every wine listed in the wine list photo.",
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

EXTRACT_PROMPT = (
    "This is a photo of a restaurant wine list. Record every wine on it. "
    "Use the section headings (e.g., 'Reds', 'Sparkling') to decide each wine's color. "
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


@st.cache_data(show_spinner=False)
def extract_wines(file_bytes: bytes) -> pd.DataFrame:
    """Send the photo to Claude and get back a table of wines (cached, so the same photo is only paid for once)."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=4000,
        tools=[WINE_TOOL],
        tool_choice={"type": "tool", "name": "record_wines"},  # always answer with the tool
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": prepare_image(file_bytes)}},
                {"type": "text", "text": EXTRACT_PROMPT},
            ],
        }],
    )
    wines = next(block.input["wines"] for block in response.content if block.type == "tool_use")
    return pd.DataFrame(wines)


# ---------------------------------------------------------------- page
photo = st.file_uploader("Upload a photo of the wine list", type=["jpg", "jpeg", "png", "webp"])
if photo is None:
    photo = st.camera_input("...or take a photo")

if photo is not None:
    st.image(photo, caption="Your wine list", width="stretch")
    if st.button("Read the wine list", type="primary"):
        with st.spinner("Reading the wine list..."):
            try:
                st.session_state["wines"] = extract_wines(photo.getvalue())
            except anthropic.APIError as e:
                st.error(f"Claude couldn't read the list: {e}")

if "wines" in st.session_state:
    wines = st.session_state["wines"]
    st.subheader(f"Found {len(wines)} wines")
    st.dataframe(wines, width="stretch", hide_index=True)
