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
        assert upd["human_reviewed"] is True
        assert upd["probability"] == rev_rows[0]["probability"]  # model score is preserved
        assert upd["analytics"]["auto_matches"] == before_analytics["auto_matches"] + 1
        assert upd["analytics"]["reviews_needed"] == before_analytics["reviews_needed"] - 1
        assert upd["analytics"]["confidence_histogram"] == before_analytics["confidence_histogram"]


# ---------------------------------------------------------------------------
# Regression tests for audit fixes
# ---------------------------------------------------------------------------
from engine import canon_country, norm_addr, norm_name  # noqa: E402

COLS = {"business_name": {"a": ["business_name"], "b": ["business_name"]},
        "business_address": {"a": ["business_address"], "b": ["business_address"]},
        "country": {"a": ["country"], "b": ["country"]}}


def _upload(name, text):
    r = client.post("/datasets", files={"file": (name, text.encode("utf-8"), "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _run(a_csv, b_csv, mapping=COLS):
    a, b = _upload("a.csv", a_csv), _upload("b.csv", b_csv)
    job = client.post("/jobs", json={"dataset_a_id": a, "dataset_b_id": b, "mapping_config": mapping}).json()
    return job["id"], client.get(f"/jobs/{job['id']}").json()


def test_probe_country_mismatch_is_non_match():
    body = {"name_a": "Apple Inc", "address_a": "1 Infinite Loop, Cupertino, CA", "country_a": "US",
            "name_b": "Apple Inc", "address_b": "1 Infinite Loop, Cupertino, CA", "country_b": "India"}
    data = client.post("/resolve-pair", json=body).json()
    assert data["decision"] == "NON_MATCH"
    assert any("Countries differ" in w for w in data["warnings"])


def test_country_aliases_gate_together():
    assert canon_country("US") == canon_country("USA") == canon_country("United States")
    hdr = "business_name,business_address,country\n"
    _, job = _run(hdr + "Foo Inc,1 Main St,United States\n", hdr + "Foo Inc,1 Main Street,USA\n")
    assert job["status"] == "COMPLETED", job


def test_five_digit_house_number_is_not_a_zip():
    assert norm_addr("17560 Ellis Road, Tahlequah, OK", "US")["postal"] == ""
    assert norm_addr("1 Main St, Austin, TX 78701", "US")["postal"] == "78701"
    assert norm_addr("12 MG Road, Pune 411001", "India")["postal"] == "411001"


def test_li_is_only_a_legal_suffix_in_indic_script():
    assert norm_name("Li Auto Inc")["name_core"] == "li auto"
    assert "ltd" in norm_name("अल ब्लू कंसल्टेंसी प्रा. लि.")["legal_class"]


def test_bad_mapping_column_fails_job():
    hdr = "business_name,business_address,country\n"
    bad = {"business_name": {"a": ["nope"], "b": ["nope"]}}
    _, job = _run(hdr + "Foo,1 St,US\n", hdr + "Foo,1 St,US\n", bad)
    assert job["status"] == "FAILED" and "not found" in job["error"]


def test_export_neutralises_formulas_and_has_header_when_empty():
    hdr = "business_name,business_address,country\n"
    row = '"=HYPERLINK(""http://evil"")",1 Main St,US\n'
    jid, job = _run(hdr + row, hdr + row)
    assert job["status"] == "COMPLETED"
    csv_text = client.get(f"/jobs/{jid}/export").text
    assert "'=HYPERLINK" in csv_text and ",=HYPERLINK" not in csv_text
    empty = client.get(f"/jobs/{jid}/export?type=review").text
    assert empty.startswith("source1_entity_id")


def test_upload_limits_and_latin1():
    big = "business_name,business_address,country\n" + "Foo,1 St,US\n" * 6000
    assert client.post("/datasets", files={"file": ("big.csv", big.encode(), "text/csv")}).status_code == 400
    latin = "business_name,business_address,country\nCaf\xe9,rue,France\n".encode("latin-1")
    r = client.post("/datasets", files={"file": ("l.csv", latin, "text/csv")}).json()
    assert r["profile_data"]["samples"][0]["business_name"] == "Caf\u00e9"


def test_blocking_chunk_boundaries_and_server_side_search():
    """600 reference rows span three 256-row chunks; every row must still find its twin."""
    n = 600
    hdr = "entity_id,business_name,business_address,country\n"
    a = "".join(f"A{i},Company{i:04d} Trading,{i} Market Road Pune,India\n" for i in range(n))
    b = "".join(f"B{i},COMPANY{i:04d} TRADING PVT LTD,{i} MARKET RD PUNE,India\n" for i in range(n))
    jid, job = _run(hdr + a, hdr + b)
    assert job["status"] == "COMPLETED", job
    assert client.get(f"/jobs/{jid}/analytics").json()["total_blocked"] == n * 6

    found, page = set(), 1
    while True:
        rows = client.get(f"/jobs/{jid}/results?decision=MATCH&page={page}&page_size=500").json()
        if not rows:
            break
        found |= {(p["record_a_id"], p["record_b_id"]) for p in rows}
        page += 1
    assert all((f"A{i}", f"B{i}") in found for i in range(n)), "a true pair was lost at a chunk boundary"

    r = client.get(f"/jobs/{jid}/results?q=company0599&page_size=50")
    assert r.status_code == 200 and int(r.headers["X-Total-Count"]) >= 1
    assert all("company0599" in str(p["record_a_data"]).lower() + str(p["record_b_data"]).lower() for p in r.json())
