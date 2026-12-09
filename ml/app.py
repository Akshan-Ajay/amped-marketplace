import json
import requests
import streamlit as st

st.set_page_config(page_title="AMPED Dashboard", layout="wide")

DEFAULT_API_URL = "http://127.0.0.1:8000"

with st.sidebar:
    st.title("AMPED Control")
    api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL).rstrip("/")

    if st.button("Check API Health"):
        try:
            r = requests.get(f"{api_url}/health", timeout=10)
            r.raise_for_status()
            st.success("API Online")
            st.json(r.json())
        except Exception as exc:
            st.error(f"Health check failed: {exc}")

st.title("AMPED — Adaptive Markdown & Pricing Engine")
st.caption("Interactive client for demand forecasting, spoilage assessment, floor-guarded pricing, and live feedback.")

tab_forecast, tab_spoilage, tab_recommend, tab_feedback = st.tabs([
    "Demand Forecast",
    "Spoilage Risk",
    "Markdown Recommendation",
    "Feedback & Elasticity",
])

# ------------------------------------------------------------------------------
# TAB 1: FORECAST
# ------------------------------------------------------------------------------
with tab_forecast:
    st.subheader("Daily Demand Forecast")
    col1, col2, col3 = st.columns(3)
    with col1:
        f_store = st.number_input("Store Number", min_value=0, value=45, key="f_store")
        f_item = st.number_input("Item Number", min_value=0, value=1503844, key="f_item")
        f_family = st.text_input("Family", value="PRODUCE", key="f_family")
        f_dow = st.number_input("Day of Week (0-6)", min_value=0, max_value=6, value=4, key="f_dow")
    with col2:
        f_lag1 = st.number_input("Lag 1 Sales", min_value=0.0, value=45.0, key="f_lag1")
        f_lag7 = st.number_input("Lag 7 Sales", min_value=0.0, value=40.0, key="f_lag7")
        f_rm7 = st.number_input("7-Day Rolling Mean (rm7)", min_value=0.0, value=42.0, key="f_rm7")
        f_rm14 = st.number_input("14-Day Rolling Mean (rm14)", min_value=0.0, value=41.0, key="f_rm14")
    with col3:
        f_rm28 = st.number_input("28-Day Rolling Mean (rm28)", min_value=0.0, value=39.0, key="f_rm28")
        f_same_dow = st.number_input("Same DOW Mean (4w)", min_value=0.0, value=44.0, key="f_same_dow")
        f_promo = st.number_input("On Promotion (0/1)", min_value=0.0, max_value=1.0, value=0.0, key="f_promo")
        use_hist = st.checkbox("Include 28-day sequence history for sequence models", value=False)

    payload_item = {
        "store_nbr": int(f_store),
        "item_nbr": int(f_item),
        "family": f_family.strip().upper(),
        "lag_1": float(f_lag1),
        "lag_7": float(f_lag7),
        "rm7": float(f_rm7),
        "rm14": float(f_rm14),
        "rm28": float(f_rm28),
        "same_dow_mean_4": float(f_same_dow),
        "dow": int(f_dow),
        "onpromotion": float(f_promo),
    }
    if use_hist:
        payload_item["history_sales_28"] = [float(f_rm7)] * 28
        payload_item["history_promo_28"] = [float(f_promo)] * 28

    if st.button("Run Forecast", type="primary"):
        try:
            resp = requests.post(f"{api_url}/forecast", json={"items": [payload_item]}, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            pred_val = data["forecasts"][0]["predicted_daily_units"]
            st.metric("Predicted Daily Units", f"{pred_val:.4f}")
            st.json(data)
        except Exception as exc:
            st.error(f"Forecast request failed: {exc}")

# ------------------------------------------------------------------------------
# TAB 2: SPOILAGE
# ------------------------------------------------------------------------------
with tab_spoilage:
    st.subheader("Batch Spoilage Risk Assessment")
    c1, c2, c3 = st.columns(3)
    with c1:
        s_store = st.number_input("Store Number", min_value=0, value=45, key="s_store")
        s_item = st.number_input("Item Number", min_value=0, value=1503844, key="s_item")
        s_family = st.text_input("Family", value="PRODUCE", key="s_family")
        s_dow = st.number_input("Day of Week (0-6)", min_value=0, max_value=6, value=5, key="s_dow")
    with c2:
        s_stock = st.number_input("Current Stock (units)", min_value=0.1, value=220.0, key="s_stock")
        s_life = st.number_input("Shelf Life (days)", min_value=1, max_value=30, value=2, key="s_life")
        s_forecast = st.number_input("Daily Forecast Override", min_value=0.0, value=35.0, key="s_forecast")
    with c3:
        s_rm7 = st.number_input("rm7", min_value=0.0, value=35.0, key="s_rm7")
        s_rm14 = st.number_input("rm14", min_value=0.0, value=34.0, key="s_rm14")
        s_rm28 = st.number_input("rm28", min_value=0.0, value=33.0, key="s_rm28")
        s_rs7 = st.number_input("rs7", min_value=0.0, value=6.0, key="s_rs7")

    if st.button("Assess Spoilage", type="primary"):
        batch_payload = {
            "batches": [
                {
                    "store_nbr": int(s_store),
                    "item_nbr": int(s_item),
                    "family": s_family.strip().upper(),
                    "stock": float(s_stock),
                    "shelf_life_days": int(s_life),
                    "daily_forecast": float(s_forecast),
                    "rm7": float(s_rm7),
                    "rm14": float(s_rm14),
                    "rm28": float(s_rm28),
                    "rs7": float(s_rs7),
                    "lag_1": float(s_rm7),
                    "same_dow_mean_4": float(s_rm7),
                    "dow": int(s_dow),
                }
            ]
        }
        try:
            resp = requests.post(f"{api_url}/spoilage", json=batch_payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            item_res = data["assessments"][0]
            m1, m2, m3 = st.columns(3)
            m1.metric("Spoilage Probability", f"{item_res['spoilage_probability']:.4f}")
            m2.metric("High Risk", str(item_res["high_risk"]))
            m3.metric("Threshold", f"{data['threshold']:.4f}")
            st.json(data)
        except Exception as exc:
            st.error(f"Spoilage request failed: {exc}")

# ------------------------------------------------------------------------------
# TAB 3: RECOMMEND
# ------------------------------------------------------------------------------
with tab_recommend:
    st.subheader("Dynamic Markdown Recommendation")
    r1, r2, r3 = st.columns(3)
    with r1:
        r_store = st.number_input("Store Number", min_value=0, value=45, key="r_store")
        r_item = st.number_input("Item Number", min_value=0, value=1503844, key="r_item")
        r_family = st.text_input("Family", value="PRODUCE", key="r_family")
        r_dow = st.number_input("Day of Week (0-6)", min_value=0, max_value=6, value=6, key="r_dow")
    with r2:
        r_stock = st.number_input("Remaining Stock", min_value=0.1, value=120.0, key="r_stock")
        r_life = st.number_input("Initial Shelf Life (days)", min_value=1, max_value=30, value=4, key="r_life")
        r_days_rem = st.number_input("Days Remaining", min_value=0.1, max_value=30.0, value=1.0, key="r_days_rem")
        r_forecast = st.number_input("Daily Forecast", min_value=0.0, value=40.0, key="r_forecast")
    with r3:
        r_price = st.number_input("Base Price (P0)", min_value=0.01, value=5.0, key="r_price")
        r_cogs = st.number_input("COGS", min_value=0.0, value=3.0, key="r_cogs")
        r_margin = st.number_input("Min Margin (e.g. 0.05 = 5%)", min_value=0.0, max_value=0.95, value=0.05, step=0.01, key="r_margin")
        use_custom_e = st.checkbox("Override elasticity manually", value=False)
        r_elast = st.number_input("Manual Elasticity", min_value=0.1, max_value=5.0, value=1.8, step=0.1, disabled=not use_custom_e, key="r_elast")

    if st.button("Get Recommendation", type="primary"):
        rec_payload = {
            "store_nbr": int(r_store),
            "item_nbr": int(r_item),
            "family": r_family.strip().upper(),
            "stock": float(r_stock),
            "shelf_life_days": int(r_life),
            "days_remaining": float(r_days_rem),
            "daily_forecast": float(r_forecast),
            "base_price": float(r_price),
            "cogs": float(r_cogs),
            "min_margin": float(r_margin),
            "rm7": float(r_forecast),
            "rs7": 7.0,
            "lag_1": float(r_forecast),
            "same_dow_mean_4": float(r_forecast),
            "dow": int(r_dow),
        }
        if use_custom_e:
            rec_payload["elasticity"] = float(r_elast)

        try:
            resp = requests.post(f"{api_url}/recommend", json=rec_payload, timeout=15)
            resp.raise_for_status()
            res = resp.json()
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Recommended Discount", f"{res['recommended_discount_pct']:.1f}%")
            k2.metric("Recommended Price", f"{res['recommended_price']:.4f}")
            k3.metric("Price Floor", f"{res['price_floor']:.4f}")
            k4.metric("Elasticity Used", f"{res['elasticity_used']:.4f}")

            k5, k6, k7 = st.columns(3)
            k5.metric("Expected Sold (Rem.)", f"{res['expected_units_sold_remaining']:.2f}")
            k6.metric("Expected Unsold", f"{res['expected_unsold_units']:.2f}")
            k7.metric("Guardrail OK", str(res["guardrail_ok"]))
            st.json(res)
        except Exception as exc:
            st.error(f"Recommendation request failed: {exc}")

# ------------------------------------------------------------------------------
# TAB 4: FEEDBACK & ELASTICITY SUMMARY
# ------------------------------------------------------------------------------
with tab_feedback:
    st.subheader("Log Realized Outcome & View Learned Elasticity")
    fb1, fb2, fb3 = st.columns(3)
    with fb1:
        fb_store = st.number_input("Store Number", min_value=0, value=45, key="fb_store")
        fb_item = st.number_input("Item Number", min_value=0, value=1503844, key="fb_item")
        fb_family = st.text_input("Family", value="PRODUCE", key="fb_family")
    with fb2:
        fb_disc = st.number_input("Discount Applied (0.0 to 0.99)", min_value=0.0, max_value=0.99, value=0.20, step=0.05, key="fb_disc")
        fb_sold = st.number_input("Actual Units Sold", min_value=0.0, value=175.0, key="fb_sold")
        fb_spoiled = st.number_input("Unsold / Spoiled Units", min_value=0.0, value=5.0, key="fb_spoiled")
    with fb3:
        fb_base = st.number_input("Baseline Expected Units", min_value=0.1, value=126.0, key="fb_base")
        fb_notes = st.text_input("Notes", value="End-of-day batch check", key="fb_notes")

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("Submit Feedback", type="primary"):
            fb_payload = {
                "store_nbr": int(fb_store),
                "item_nbr": int(fb_item),
                "family": fb_family.strip().upper(),
                "discount_applied": float(fb_disc),
                "actual_units_sold": float(fb_sold),
                "unsold_spoiled_units": float(fb_spoiled),
                "baseline_expected_units": float(fb_base),
                "notes": fb_notes.strip() or None,
            }
            try:
                resp = requests.post(f"{api_url}/feedback", json=fb_payload, timeout=15)
                resp.raise_for_status()
                st.success("Feedback recorded")
                st.json(resp.json())
            except Exception as exc:
                st.error(f"Feedback submit failed: {exc}")

    with col_btn2:
        if st.button("Refresh Elasticity Summary"):
            try:
                resp = requests.get(f"{api_url}/feedback/summary", timeout=15)
                resp.raise_for_status()
                st.json(resp.json())
            except Exception as exc:
                st.error(f"Summary fetch failed: {exc}")