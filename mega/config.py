"""League constants for Mega Bowl 2026 (Yahoo league 173489)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

LEAGUE_ID = "173489"
LEAGUE_KEY_GAME = "nfl"  # Yahoo game code; league_key = "<game_id>.l.173489" when using the API
LEAGUE_URL = f"https://football.fantasysports.yahoo.com/f1/{LEAGUE_ID}"

N_TEAMS = 12
N_ROUNDS = 15
MY_SEAT = 8
MY_TEAM = "TaylorMade"
SCORING_NAME = "half-PPR"

# Current Yahoo team names by draft seat (seat = R1 pick order from the draft results page).
TEAM_BY_SEAT = {
    1: "deez nuts",
    2: "Burrow-Chase combo",   # was "TyRick Hill"; confirmed by 13 of 15 draft picks still on that roster (2026-09-18)
    3: "Undisputed",
    4: "MAYE DAY MAYE DAY",        # was "Heartbreak Drake"; confirmed by 10 of 15 draft picks still on that roster (2026-11-22)
    5: "Killa Cam",                # was "L'OL" (Nov 22-30 2026) and "L'Omar"; Yahoo's draft page lists it at pick 5, and 9 of seat 5's 15 picks are still on it (2026-12-09)
    6: "Allen Moore connection",   # was "Barkley’s Balls Deep" (Andrew), renamed 2026-10-01
    7: "Saquon Hater",             # was "Saquon Enjoyer" and before that "A Place in the Hampton" (Alex), renamed 2026-10-05
    8: "TaylorMade",
    9: "Revenge of the Smith",
    10: "Don R.I.C.O",
    11: "BillsMafia",
    12: "Crabcakes and Football",
}
SEAT_BY_TEAM = {v: k for k, v in TEAM_BY_SEAT.items()}
# Earlier names, which older files (scores, fixtures, snapshots) still carry. Matched by
# manager and roster overlap, never by what the new name suggests — see mega/teams.py.
FORMER_NAMES = {
    "TyRick Hill": 2,
    "Barkley’s Balls Deep": 6,
    "Barkley's Balls Deep": 6,
    "A Place in the Hampton": 7,
    "Saquon Enjoyer": 7,
    "Heartbreak Drake": 4,
    "L'Omar": 5,
    "L'OL": 5,
}
# Manager names as the standings page shows them. Teams get renamed; managers haven't,
# so this is what pins a renamed team to its seat (mega/teams.py).
MANAGER_BY_SEAT = {
    1: "J", 2: "Ricardo", 3: "Jamie", 4: "Yasser", 5: "justin", 6: "Andrew",
    7: "Alex", 8: "Christopher", 9: "julian", 10: "xavier", 11: "Evan", 12: "Colin",
}

# Names as they appear in the draft-board HTML (some were renamed since draft day).
DRAFT_BOARD_NAME_BY_SEAT = {
    1: "deez nuts", 2: "TyRick Hill", 3: "Undisputed", 4: "Any Given Ya…",
    5: "L'Omar", 6: "I Chase Brow…", 7: "Bed Bath & B…", 8: "TaylorMade",
    9: "JAH PLS", 10: "Play Action …", 11: "BillsMafia", 12: "Crabcakes an…",
}

# Yahoo default half-PPR scoring (edit if the league uses bonuses).
SCORING = dict(
    pass_yd=0.04, pass_td=4, pass_int=-1,
    rush_yd=0.10, rush_td=6,
    rec=0.5, rec_yd=0.10, rec_td=6,
    fum_lost=-2, two_pt=2, ret_td=6,
)

# Starting lineup: 1 QB, 2 RB, 2 WR, 1 TE, 1 W/R (flex), 1 K, 1 DEF.
LINEUP = {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "W/R": 1, "K": 1, "DEF": 1}
IR_SLOTS = 1   # Yahoo league settings, "Roster Positions: ... BN x6, IR" (read 2026-09-30)
# Yahoo league settings "Trade End Date: November 28, 2026" (read 2026-10-14). Trades
# processed after this day are rejected, so the Trades page closes and Playoffs takes over.
TRADE_DEADLINE = "2026-11-28"


def trades_open(today=None) -> bool:
    """True through the deadline day itself (Eastern — Yahoo's league clock)."""
    import datetime as dt
    from zoneinfo import ZoneInfo
    today = today or dt.datetime.now(ZoneInfo("America/New_York")).date()
    return today <= dt.date.fromisoformat(TRADE_DEADLINE)
# The flex is W/R: RB or WR only. A TE can't start there in Mega Bowl (Chris, 2026-09-18) —
# this used to include TE, which let Start/Sit put a second tight end in an illegal slot.
FLEX_ELIGIBLE = {"RB", "WR"}

NEWS_FEEDS = [
    "https://www.espn.com/espn/rss/nfl/news",
    "https://www.rotowire.com/rss/news.php?sport=NFL",
    "https://profootballtalk.nbcsports.com/feed/",
]
