import urllib.request
import urllib.error
import json

BASE_URL = "http://127.0.0.1:8000"


def post_json(path: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = body
        return exc.code, parsed


def get_json(path: str):
    try:
        with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = body
        return exc.code, parsed


def run_tests():
    # 1. /forecast with minimal fields (missing optional history) and with history_sales_28
    status, res = post_json("/forecast", {
        "items": [
            {
                "store_nbr": 45,
                "item_nbr": 1503844,
                "family": "PRODUCE",
                "lag_1": 45.0,
                "lag_7": 40.0,
                "rm7": 42.0,
                "rm14": 41.0,
                "rm28": 39.0,
                "same_dow_mean_4": 44.0,
                "dow": 4,
            },
            {
                "store_nbr": 45,
                "item_nbr": 1503844,
                "family": "PRODUCE",
                "lag_1": 45.0,
                "lag_7": 40.0,
                "rm7": 42.0,
                "rm14": 41.0,
                "rm28": 39.0,
                "same_dow_mean_4": 44.0,
                "dow": 4,
                "history_sales_28": [38.0 + (i % 5) * 2.0 for i in range(28)],
                "history_promo_28": [0.0] * 28,
            },
        ]
    })
    print(f"[1] /forecast -> status={status}")
    print(json.dumps(res, indent=2))

    # 2. /spoilage with explicit daily_forecast and missing optional fields
    status, res = post_json("/spoilage", {
        "batches": [
            {
                "store_nbr": 45,
                "item_nbr": 1503844,
                "family": "PRODUCE",
                "stock": 220.0,
                "shelf_life_days": 2,
                "daily_forecast": 35.0,
                "rm7": 35.0,
                "rm14": 34.0,
                "rm28": 33.0,
                "rs7": 6.0,
                "lag_1": 34.0,
                "same_dow_mean_4": 36.0,
                "dow": 5,
            }
        ]
    })
    print(f"\n[2] /spoilage -> status={status}")
    print(json.dumps(res, indent=2))

    # 3. /recommend edge cases
    edge_cases = [
        (
            "3a. Last day urgency (days_remaining=1, high stock)",
            {
                "store_nbr": 45,
                "item_nbr": 1503844,
                "family": "PRODUCE",
                "stock": 120.0,
                "shelf_life_days": 4,
                "days_remaining": 1.0,
                "daily_forecast": 40.0,
                "base_price": 5.0,
                "cogs": 3.0,
                "min_margin": 0.05,
                "elasticity": 1.8,
                "rm7": 40.0,
                "rs7": 7.0,
                "lag_1": 38.0,
                "same_dow_mean_4": 41.0,
                "dow": 6,
            },
        ),
        (
            "3b. Tight margin floor (high COGS + margin -> small max discount)",
            {
                "store_nbr": 45,
                "item_nbr": 1503844,
                "family": "PRODUCE",
                "stock": 200.0,
                "shelf_life_days": 3,
                "daily_forecast": 40.0,
                "base_price": 5.0,
                "cogs": 4.2,
                "min_margin": 0.15,
                "elasticity": 2.0,
                "rm7": 40.0,
                "rs7": 7.0,
                "lag_1": 38.0,
                "same_dow_mean_4": 41.0,
                "dow": 4,
            },
        ),
        (
            "3c. Low elasticity (0.1 -> clamped to 0.2 inside optimizer)",
            {
                "store_nbr": 45,
                "item_nbr": 1503844,
                "family": "PRODUCE",
                "stock": 160.0,
                "shelf_life_days": 3,
                "daily_forecast": 40.0,
                "base_price": 5.0,
                "cogs": 2.5,
                "min_margin": 0.05,
                "elasticity": 0.1,
                "rm7": 40.0,
                "rs7": 7.0,
                "lag_1": 38.0,
                "same_dow_mean_4": 41.0,
                "dow": 4,
            },
        ),
        (
            "3d. Invalid input check (stock <= 0 should return 422)",
            {
                "store_nbr": 45,
                "item_nbr": 1503844,
                "family": "PRODUCE",
                "stock": -5.0,
                "shelf_life_days": 3,
                "base_price": 5.0,
                "cogs": 3.0,
            },
        ),
    ]

    for title, payload in edge_cases:
        status, res = post_json("/recommend", payload)
        print(f"\n{title} -> status={status}")
        print(json.dumps(res, indent=2))

    # 4. /feedback + /feedback/summary + /recommend elasticity pick-up
    fb_payload = {
        "store_nbr": 45,
        "item_nbr": 1503844,
        "family": "PRODUCE",
        "discount_applied": 0.20,
        "actual_units_sold": 175.0,
        "unsold_spoiled_units": 5.0,
        "baseline_expected_units": 126.0,
        "notes": "Automated feedback test",
    }
    status, fb_res = post_json("/feedback", fb_payload)
    print(f"\n[4a] POST /feedback -> status={status}")
    print(json.dumps(fb_res, indent=2))

    status, sum_res = get_json("/feedback/summary")
    print(f"\n[4b] GET /feedback/summary -> status={status}")
    print(json.dumps(sum_res, indent=2))

    status, rec_learned = post_json("/recommend", {
        "store_nbr": 45,
        "item_nbr": 1503844,
        "family": "PRODUCE",
        "stock": 120.0,
        "shelf_life_days": 3,
        "days_remaining": 2.0,
        "daily_forecast": 40.0,
        "base_price": 5.0,
        "cogs": 2.5,
        "min_margin": 0.05,
        "rm7": 40.0,
        "rs7": 7.0,
        "lag_1": 38.0,
        "same_dow_mean_4": 41.0,
        "dow": 4,
    })
    print(f"\n[4c] POST /recommend (omitted elasticity -> uses learned) -> status={status}")
    print(json.dumps(rec_learned, indent=2))

    expected_e = sum_res.get("elasticities", {}).get("45:1503844:PRODUCE", {}).get("elasticity")
    actual_e = rec_learned.get("elasticity_used")
    assert actual_e == expected_e, f"Expected elasticity_used={expected_e}, got {actual_e}"
    print(f"\n[ASSERT OK] elasticity_used ({actual_e}) matches tracked series elasticity.")


if __name__ == "__main__":
    run_tests()