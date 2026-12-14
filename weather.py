import pandas as pd
import requests

DAILY = ["temperature_2m_max", "temperature_2m_min", "precipitation_sum", "wind_speed_10m_max", "relative_humidity_2m_mean"]


def get_json(url, **params):
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def find_city(name):
    results = get_json("https://geocoding-api.open-meteo.com/v1/search", name=name, count=1).get("results")
    if not results:
        raise ValueError("City not found. Check the spelling.")
    return results[0]


def forecast(city):
    return get_json("https://api.open-meteo.com/v1/forecast", latitude=city["latitude"], longitude=city["longitude"],
                    timezone="auto", past_days=1, daily=",".join(DAILY),
                    current="temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,precipitation")


def history(city):
    data = get_json("https://archive-api.open-meteo.com/v1/archive", latitude=city["latitude"], longitude=city["longitude"],
                    timezone="auto", start_date="2015-01-01", end_date="2025-12-31", daily=",".join(DAILY))
    return pd.DataFrame(data["daily"])


def features(df):
    x = df[DAILY].copy()
    x["month"] = pd.to_datetime(df["time"]).dt.month
    return x
