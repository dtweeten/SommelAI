"""
Tests the recommender on a sample wine list with 15 tastes a sommelier would know the answer to.
Run:  python evaluate.py

Scores two ways:
  Top-3: at least one expected wine is in the model's top 3 (lenient)
  Top-1: the model's #1 pick is an expected wine (strict)
The expected answers were written before looking at the model's picks.
"""

from recommender import Recommender

# A realistic sample wine list (real wineries, made-up prices)
WINE_LIST = [
    {"name": "Veuve Clicquot Yellow Label Brut", "grape": None, "region": "Champagne", "price_bottle": 120},
    {"name": "La Marca Prosecco", "grape": None, "region": "Prosecco", "price_bottle": 48},
    {"name": "Segura Viudas Brut Reserva", "grape": "Sparkling Blend", "region": "Cava", "price_bottle": 42},
    {"name": "Whispering Angel", "grape": None, "region": "Côtes de Provence", "price_bottle": 58},
    {"name": "Domaine de la Mordorée Tavel", "grape": None, "region": "Tavel", "price_bottle": 62},
    {"name": "Kim Crawford Sauvignon Blanc", "grape": "Sauvignon Blanc", "region": "Marlborough", "price_bottle": 46},
    {"name": "Pascal Jolivet Sancerre", "grape": None, "region": "Sancerre", "price_bottle": 78},
    {"name": "William Fèvre Chablis", "grape": None, "region": "Chablis", "price_bottle": 72},
    {"name": "Trimbach Riesling", "grape": "Riesling", "region": "Alsace", "price_bottle": 60},
    {"name": "Martín Códax Albariño", "grape": None, "region": "Rías Baixas", "price_bottle": 44},
    {"name": "Hirsch Grüner Veltliner", "grape": "Grüner Veltliner", "region": "Kamptal", "price_bottle": 52},
    {"name": "Sonoma-Cutrer Chardonnay", "grape": "Chardonnay", "region": "Russian River Valley", "price_bottle": 64},
    {"name": "E. Guigal Condrieu", "grape": None, "region": "Condrieu", "price_bottle": 110},
    {"name": "Domaine Drouhin Pinot Noir", "grape": "Pinot Noir", "region": "Willamette Valley", "price_bottle": 85},
    {"name": "Georges Duboeuf Fleurie", "grape": None, "region": "Fleurie", "price_bottle": 50},
    {"name": "Antinori Pèppoli Chianti Classico", "grape": None, "region": "Chianti Classico", "price_bottle": 56},
    {"name": "La Rioja Alta Viña Ardanza", "grape": None, "region": "Rioja", "price_bottle": 75},
    {"name": "Catena Malbec", "grape": "Malbec", "region": "Mendoza", "price_bottle": 52},
    {"name": "Ridge Three Valleys", "grape": "Zinfandel", "region": "Sonoma County", "price_bottle": 68},
    {"name": "Vietti Barolo Castiglione", "grape": None, "region": "Barolo", "price_bottle": 135},
    {"name": "Château de Beaucastel", "grape": None, "region": "Châteauneuf-du-Pape", "price_bottle": 165},
    {"name": "Allegrini Amarone", "grape": None, "region": "Amarone della Valpolicella", "price_bottle": 120},
    {"name": "Two Hands Gnarly Dudes", "grape": "Shiraz", "region": "Barossa Valley", "price_bottle": 70},
    {"name": "Silver Oak Cabernet Sauvignon", "grape": "Cabernet Sauvignon", "region": "Alexander Valley", "price_bottle": 175},
    {"name": "Taylor Fladgate 10 Year Tawny", "grape": None, "region": "Port", "price_bottle": 90},
]

# Each test: a taste, any filters, and the wines a sommelier would expect
TEST_CASES = [
    {"taste": "crisp citrus mineral zesty", "filters": {"color": "white", "max_price": 80},
     "expect": ["Kim Crawford Sauvignon Blanc", "Pascal Jolivet Sancerre", "William Fèvre Chablis",
                "Martín Códax Albariño", "Hirsch Grüner Veltliner"]},
    {"taste": "light cherry earthy silky", "filters": {"color": "red", "body": "light"},
     "expect": ["Domaine Drouhin Pinot Noir", "Georges Duboeuf Fleurie", "Antinori Pèppoli Chianti Classico"]},
    {"taste": "bold dark fruit oak tannins", "filters": {"color": "red", "body": "full"},
     "expect": ["Silver Oak Cabernet Sauvignon", "Two Hands Gnarly Dudes", "Vietti Barolo Castiglione",
                "Château de Beaucastel", "Allegrini Amarone"]},
    {"taste": "rich buttery oak vanilla", "filters": {"color": "white"},
     "expect": ["Sonoma-Cutrer Chardonnay", "E. Guigal Condrieu"]},
    {"taste": "peach apricot floral honeysuckle", "filters": {"color": "white"},
     "expect": ["E. Guigal Condrieu", "Trimbach Riesling"]},
    {"taste": "green apple lime steely", "filters": {"color": "white"},
     "expect": ["William Fèvre Chablis", "Trimbach Riesling", "Hirsch Grüner Veltliner", "Pascal Jolivet Sancerre"]},
    {"taste": "white pepper green bean crisp", "filters": {"color": "white"},
     "expect": ["Hirsch Grüner Veltliner"]},
    {"taste": "jammy ripe blackberry pepper", "filters": {"color": "red"},
     "expect": ["Ridge Three Valleys", "Two Hands Gnarly Dudes", "Catena Malbec"]},
    {"taste": "plum velvety smooth", "filters": {"color": "red", "max_price": 60},
     "expect": ["Catena Malbec"]},
    {"taste": "earthy leather tobacco dried cherry", "filters": {"color": "red"},
     "expect": ["La Rioja Alta Viña Ardanza", "Vietti Barolo Castiglione", "Antinori Pèppoli Chianti Classico"]},
    {"taste": "tar roses firm tannins", "filters": {"color": "red"},
     "expect": ["Vietti Barolo Castiglione"]},
    {"taste": "sweet caramel nutty dried fruit", "filters": {},
     "expect": ["Taylor Fladgate 10 Year Tawny"]},
    {"taste": "strawberry fresh dry", "filters": {"color": "rosé"},
     "expect": ["Whispering Angel", "Domaine de la Mordorée Tavel"]},
    {"taste": "toasty apple brioche", "filters": {"color": "sparkling"},
     "expect": ["Veuve Clicquot Yellow Label Brut"]},
    {"taste": "light fruity bubbles", "filters": {"color": "sparkling", "max_price": 50},
     "expect": ["La Marca Prosecco", "Segura Viudas Brut Reserva"]},
]


def evaluate(rec):
    top3_hits, top1_hits = 0, 0
    for case in TEST_CASES:
        top3 = rec.recommend(WINE_LIST, case["taste"], n=3, **case["filters"])
        picked = [] if top3.empty else list(top3["wine"])
        in_top3 = any(w in case["expect"] for w in picked)
        is_top1 = bool(picked) and picked[0] in case["expect"]
        top3_hits += in_top3
        top1_hits += is_top1
        print("✅" if in_top3 else "❌", "🥇" if is_top1 else "  ", case["taste"], "→", picked)

    total = len(TEST_CASES)
    print(f"\nTop-3: {top3_hits}/{total} ({100 * top3_hits / total:.0f}%)")
    print(f"Top-1: {top1_hits}/{total} ({100 * top1_hits / total:.0f}%)")


if __name__ == "__main__":
    evaluate(Recommender())
