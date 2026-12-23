"""
SommelAI cards: turns recommendations into phone-friendly HTML cards,
each with a wine glass filled to the match % in the wine's color.

In a notebook:   display(HTML(cards_html(rec, picks, taste)))
In Streamlit:    st.html(cards_html(rec, picks, taste))
"""

import pandas as pd

# ---------- Wine color ----------
# Wine colors by type and body: lighter wines are paler, fuller wines are deeper
WINE_SHADES = {
    ("red", 1): "#a8324a",   # light red: ruby (Pinot Noir, Gamay)
    ("red", 2): "#7b1e3a",   # medium red: garnet (Merlot, Sangiovese)
    ("red", 3): "#4a0e2b",   # full red: deep purple (Cabernet, Syrah)
    ("white", 1): "#efe2a0", # light white: pale straw (Pinot Grigio, Sauvignon Blanc)
    ("white", 2): "#e0c25a", # medium white: yellow (Chardonnay, Chenin Blanc)
    ("white", 3): "#c9a33a", # full white: golden (Viognier, oaky Chardonnay)
}
OTHER_SHADES = {"rosé": "#ef9fb1", "sparkling": "#f2e6a8", "dessert": "#a0612a"}  # dessert: tawny amber


def wine_shade(rec, color, grapes):
    """Pick a shade from the wine's color and its grapes' average body."""
    if color in OTHER_SHADES:
        return OTHER_SHADES[color]
    levels = [rec.body_lookup[g] for g in grapes if g in rec.body_lookup]
    body = round(sum(levels) / len(levels)) if levels else 2
    return WINE_SHADES.get((color, body), "#7b1e3a")


# ---------- Glass drawing ----------
# The bowl of a wine glass, drawn as a shape
GLASS_BOWL = "M10 8 H60 C62 44 52 72 35 74 C18 72 8 44 10 8 Z"


def glass_svg(percent, fill, card_id):
    """Draw a wine glass filled up to the match percent."""
    liquid_top = 74 - (74 - 20) * percent / 100   # 100% = a generous pour, not to the rim
    return f"""
    <svg class="glass" viewBox="0 0 70 128">
      <defs><clipPath id="clip{card_id}"><path d="{GLASS_BOWL}"/></clipPath></defs>
      <path d="{GLASS_BOWL}" fill="#f7f5f1"/>
      <rect x="0" y="{liquid_top}" width="70" height="80" fill="{fill}" clip-path="url(#clip{card_id})"/>
      <path d="M17 16 C16 34 19 50 25 60" fill="none" stroke="white" stroke-width="2.5"
            stroke-linecap="round" opacity="0.6"/>
      <path d="{GLASS_BOWL}" fill="none" stroke="#333" stroke-width="1.5"/>
      <rect x="33.5" y="74" width="3" height="44" fill="#333"/>
      <ellipse cx="35" cy="120" rx="18" ry="4" fill="#f7f5f1" stroke="#333" stroke-width="1.5"/>
    </svg>"""


# ---------- Card styles (sized for phones first, wider screens second) ----------
CARD_CSS = """
<style>
  .picks { font-family: Georgia, serif; color: #222; max-width: 560px; margin: 0 auto; }
  .card { display: flex; gap: 14px; align-items: center; background: #fff;
          border: 1px solid #e6e0d8; border-radius: 14px; padding: 14px;
          margin: 0 0 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }
  .glass { width: 64px; height: auto; flex-shrink: 0; }
  .info { flex: 1; min-width: 0; }
  .rank { font-size: 12px; color: #999; letter-spacing: 0.5px; text-transform: uppercase; }
  .name { font-size: 18px; font-weight: bold; line-height: 1.25; margin: 2px 0 6px;
          overflow-wrap: anywhere; }
  .tags { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .tag { font-size: 12px; padding: 3px 9px; border-radius: 999px;
         background: #f4efe8; color: #555; font-family: -apple-system, Helvetica, Arial, sans-serif; }
  .tag.match { background: #7b1e3a; color: #fff; }
  .why p { font-size: 13px; line-height: 1.45; margin: 0 0 4px; }
  @media (max-width: 420px) {
    .card { gap: 10px; padding: 12px; }
    .glass { width: 52px; }
    .name { font-size: 16px; }
    .why p { font-size: 12.5px; }
  }
</style>
"""


def cards_html(rec, picks, taste, price_unit=None):
    """Build the HTML for all the recommendation cards.
    price_unit: optional label after the price, e.g. "glass" -> "$12 glass" """
    if picks.empty:
        return ("<p style='font-family:Georgia,serif'>No wines fit those choices. "
                "Try a wider price range or more wine types.</p>")

    cards = []
    for i, pick in picks.iterrows():
        grapes = pick["grape_list"]
        unit = f" {price_unit}" if price_unit else ""
        price_tag = f'<span class="tag">${pick["price"]:.0f}{unit}</span>' if pd.notna(pick["price"]) else ""
        why = "".join(f"<p><b>{label}:</b> {text}</p>" for label, text in rec.why(taste, grapes))
        cards.append(f"""
        <div class="card">
          {glass_svg(pick['percent'], wine_shade(rec, pick['color'], grapes), i)}
          <div class="info">
            <div class="rank">#{i + 1} pick</div>
            <div class="name">{pick['wine']}</div>
            <div class="tags">
              <span class="tag match">{pick['percent']}% match</span>
              <span class="tag">{pick['grapes']}</span>
              {price_tag}
            </div>
            <div class="why">{why}</div>
          </div>
        </div>""")
    return CARD_CSS + '<div class="picks">' + "".join(cards) + "</div>"
