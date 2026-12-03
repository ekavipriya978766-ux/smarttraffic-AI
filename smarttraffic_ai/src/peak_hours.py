"""
peak_hours.py  -  Peak-hour detection from HISTORICAL data
Peak hour = an hour whose average traffic is in the top 25% of the 24 hourly averages.
"""


def hourly_profile(df):
    """Average traffic volume for each hour (0-23)."""
    return df.groupby("hour")["traffic_volume"].mean()


def find_peak_hours(df):
    profile = hourly_profile(df)
    cutoff = profile.quantile(0.75)
    return [int(h) for h in profile[profile >= cutoff].index]


def quietest_hours(df, n=3):
    profile = hourly_profile(df)
    return [int(h) for h in profile.nsmallest(n).index]


def format_hours(hours):
    return ", ".join(f"{h:02d}:00" for h in sorted(hours))
