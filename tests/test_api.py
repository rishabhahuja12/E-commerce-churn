from fastapi.testclient import TestClient
from src.api.server import app

client = TestClient(app)


def test_api_health_and_meta():
    h = client.get("/api/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["customers"] == 1995
    assert body["transactions"] == 12117

    m = client.get("/api/meta")
    assert m.status_code == 200
    assert len(m.json()["segments"]) == 7
    assert m.json()["model_ready"] is True


def test_api_summary_and_empty_filter():
    res = client.get("/api/summary")
    assert res.status_code == 200
    data = res.json()
    assert data["empty"] is False
    assert data["kpis"]["revenue"] == 1508199.08
    assert len(data["segments"]) == 7
    assert len(data["monthly"]) > 10

    empty = client.get("/api/summary?segments=__none__")
    assert empty.status_code == 200
    assert empty.json()["empty"] is True


def test_api_customers_search_sort_pagination():
    res = client.get("/api/customers?page=1&page_size=10&sort=Monetary&direction=desc&include_scatter=true")
    assert res.status_code == 200
    data = res.json()
    assert len(data["rows"]) == 10
    assert data["total"] == 1995
    assert len(data["scatter"]) <= 900
    # Verify descending order
    assert data["rows"][0]["monetary"] >= data["rows"][-1]["monetary"]

    filtered = client.get("/api/customers?search=Champions&page_size=50")
    assert filtered.status_code == 200
    assert all(r["segment"] == "Champions" for r in filtered.json()["rows"])

    cid = data["rows"][0]["customer_id"]
    detail = client.get(f"/api/customers/{cid}")
    assert detail.status_code == 200
    dj = detail.json()
    assert dj["customer_id"] == cid
    assert len(dj["recent_orders"]) >= 1
    assert len(dj["local_shap"]) == 11

    missing = client.get("/api/customers/99999999")
    assert missing.status_code == 404


def test_api_churn_simulate_and_cohorts():
    c = client.get("/api/churn")
    assert c.status_code == 200
    cj = c.json()
    assert cj["model"]["training_mode"] == "temporal_forward"
    assert cj["model"]["xgboost"]["roc_auc"] > 0.9
    assert len(cj["model"]["shap"]) == 11

    sim = client.post(
        "/api/simulate",
        json={
            "recency": 15,
            "frequency": 12,
            "monetary": 1800,
            "purchase_interval_avg": 20,
            "tenure_days": 300,
            "category_count": 4,
        },
    )
    assert sim.status_code == 200
    sj = sim.json()
    assert 0.0 <= sj["probability"] <= 1.0
    assert sj["risk_tier"] in {"Low", "Medium", "High"}

    coh = client.get("/api/cohorts")
    assert coh.status_code == 200
    assert len(coh.json()["matrix"]) > 10
    assert "m1" in coh.json()["checkpoints"]


def test_api_exports_and_upload_validation():
    xlsx = client.get("/api/export/segments.xlsx")
    assert xlsx.status_code == 200
    assert len(xlsx.content) > 1000

    csv = client.get("/api/export/segments.csv")
    assert csv.status_code == 200
    assert "customer_id" in csv.text

    bad = client.post(
        "/api/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad.status_code == 400
