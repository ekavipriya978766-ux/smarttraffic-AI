"""
routes.py  -  Alternative suggestions (RULE-BASED)

IMPORTANT: The dataset has no road-network or map data. So these are simple
rules, NOT live route calculation. For real routes use a live map service.
"""


def suggest_alternatives(level, quiet_hours_text):
    if level == "High":
        return [
            f"Delay the trip if possible - historical data shows lighter traffic around {quiet_hours_text}.",
            "Check a parallel local road or another highway in a live map app (e.g. Google Maps) for current conditions.",
            "Consider public transport or carpooling for this time.",
        ]
    if level == "Medium":
        return [
            "Traffic is moderate. Leave a little early to be safe.",
            f"Historical data shows lighter traffic around {quiet_hours_text}.",
        ]
    return ["Traffic is expected to be low. No alternative route needed."]
