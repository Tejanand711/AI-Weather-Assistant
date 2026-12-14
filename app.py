import os

import joblib
import pandas as pd
import requests
import streamlit as st

from weather import features, find_city, forecast


def advise(now, plan):
    prompt = (f"Current weather: {now}. User's plan: {plan or 'none'}. "
              "Give short advice on clothing, outdoor activities and cautions, one bullet each.")
    r = requests.post("http://localhost:11434/api/generate", timeout=120,
                      json={"model": "mistral:7b-instruct", "prompt": prompt, "stream": False})
    r.raise_for_status()
    return r.json()["response"]


st.title("AI weather assistant")
name = st.text_input("City")
plan = st.text_input("Your plan (optional)")

if st.button("Check weather") and name:
    try:
        city = find_city(name)
        data = forecast(city)
    except (ValueError, requests.RequestException) as e:
        st.error(str(e))
        st.stop()

    now = data["current"]
    st.subheader(f"{city['name']}, {city.get('country', '')}")
    cols = st.columns(4)
    cols[0].metric("Temperature", f"{now['temperature_2m']} °C")
    cols[1].metric("Humidity", f"{now['relative_humidity_2m']}%")
    cols[2].metric("Wind", f"{now['wind_speed_10m']} km/h")
    cols[3].metric("Precipitation", f"{now['precipitation']} mm")

    days = pd.DataFrame(data["daily"])
    st.dataframe(days.iloc[1:], hide_index=True)

    saved = joblib.load("model.joblib") if os.path.exists("model.joblib") else None
    if saved and saved["city"] == city["name"]:
        # row 0 is yesterday, the last complete day
        p = saved["model"].predict_proba(features(days.iloc[[0]]))[0][1]
        st.metric("Model's rain score for today", f"{p:.0%}")
    else:
        st.info(f"To add the ML prediction, run: python train.py {city['name']}")

    with st.spinner("Writing advice…"):
        try:
            st.markdown(advise(now, plan))
        except requests.RequestException:
            st.error("No advice available. Check that Ollama is running.")
