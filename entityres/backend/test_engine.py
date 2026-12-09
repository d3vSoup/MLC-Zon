"""Unit and API integration tests for EntityRes backend."""
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_resolve_pair_indic_translit():
    res = client.post(
        "/resolve-pair",
        json={
            "name_a": "Prabhav Business Center",
            "address_a": "797, Lake Town Block A, Kolkata, Howrah, West Bengal",
            "country_a": "India",
            "name_b": "Mr Prabhav Business Services",
            "address_b": "Plot 334 797, Lake Town Block A, Kolkata, Howrah, পশ্চিমবঙ্গ",
            "country_b": "India",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["probability"] > 0.7
    assert data["decision"] in ("MATCH", "REVIEW")
    assert "wb" in data["norm_a"] and "wb" in data["norm_b"]


def test_resolve_pair_devanagari_translit():
    res = client.post(
        "/resolve-pair",
        json={
            "name_a": "Al Blue Consultancy Limited",
            "address_a": "24/7-A, Second Floor Tilak Nagar, New Delhi, West Delhi, Delhi",
            "country_a": "India",
            "name_b": "अल ब्लू कंसल्टेंसी लिमिटेड",
            "address_b": "SECOND FLOOR TILAK NAGAR, 24/7-A, NEW DELHI, WEST DELHI, Delhi",
            "country_b": "India",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["decision"] == "MATCH"
    assert data["probability"] > 0.78


def test_resolve_pair_decoy():
    res = client.post(
        "/resolve-pair",
        json={
            "name_a": "Green Logistics Private Limited",
            "address_a": "E-7, Second Floor, New Delhi, South Delhi, Delhi",
            "country_a": "India",
            "name_b": "अल ब्लू कंसल्टेंसी लिमिटेड",
            "address_b": "SECOND FLOOR TILAK NAGAR, 24/7-A, NEW DELHI, WEST DELHI, Delhi",
            "country_b": "India",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["decision"] == "NON_MATCH"


def test_full_preset_pipeline():
    demo_res = client.post("/datasets/demo/india_translit")
    assert demo_res.status_code == 200
    payload = demo_res.json()
    ds_a_id = payload["dataset_a"]["id"]
    ds_b_id = payload["dataset_b"]["id"]

    job_res = client.post(
        "/jobs",
        json={
            "dataset_a_id": ds_a_id,
            "dataset_b_id": ds_b_id,
            "mapping_config": {
                "business_name": {"a": ["business_name"], "b": ["business_name"]},
                "business_address": {"a": ["business_address"], "b": ["business_address"]},
                "country": {"a": ["country"], "b": ["country"]},
            },
        },
    )
    assert job_res.status_code == 200
    job_id = job_res.json()["id"]

    # TestClient runs BackgroundTasks synchronously before returning
    status_res = client.get(f"/jobs/{job_id}")
    assert status_res.status_code == 200
    assert status_res.json()["status"] == "COMPLETED"

    analytics_res = client.get(f"/jobs/{job_id}/analytics")
    assert analytics_res.status_code == 200
    stats = analytics_res.json()
    assert stats["total_candidates"] > 0
    assert stats["auto_matches"] > 0

    results_res = client.get(f"/jobs/{job_id}/results?page=1&page_size=20")
    assert results_res.status_code == 200
    assert len(results_res.json()) > 0


def test_quick_run_preset():
    res = client.post("/datasets/demo/france_zero_shot/quick-run")
    assert res.status_code == 200
    payload = res.json()
    job_id = payload["job"]["id"]
    status_res = client.get(f"/jobs/{job_id}")
    assert status_res.status_code == 200
    assert status_res.json()["status"] == "COMPLETED"

    # Test human review updates decision, probability, and histogram analytics
    rev_res = client.get(f"/jobs/{job_id}/results?decision=REVIEW&page=1&page_size=5")
    assert rev_res.status_code == 200
    rev_rows = rev_res.json()
    if rev_rows:
        pair_id = rev_rows[0]["id"]
        before_analytics = client.get(f"/jobs/{job_id}/analytics").json()
        post_rev = client.post(f"/jobs/{job_id}/reviews?pair_id={pair_id}", json={"label": "MATCH"})
        assert post_rev.status_code == 200
        upd = post_rev.json()
        assert upd["decision"] == "MATCH"
        assert upd["probability"] == 1.0
        assert upd["analytics"]["auto_matches"] == before_analytics["auto_matches"] + 1
        assert upd["analytics"]["reviews_needed"] == before_analytics["reviews_needed"] - 1
        assert upd["analytics"]["confidence_histogram"][-1]["count"] == before_analytics["confidence_histogram"][-1]["count"] + 1
