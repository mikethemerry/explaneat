"""Favourite experiments: the file store and the /api/favourites routes (no database)."""
import json

import pytest

from explaneat.analysis import favourites as fav

EID = "c8f3805e-bbb7-4eb9-aa07-cff73176d98c"
GID = "9022a9eb-ecf9-41ba-b138-28ed4d131c9d"


@pytest.fixture
def store(tmp_path, monkeypatch):
    p = tmp_path / "favourites.json"
    monkeypatch.setenv("EXPLANEAT_FAVOURITES_FILE", str(p))
    return p


def test_store_path_default(monkeypatch, tmp_path):
    monkeypatch.delenv("EXPLANEAT_FAVOURITES_FILE", raising=False)
    monkeypatch.setenv("EXPLANEAT_HOME", str(tmp_path / "home"))
    assert fav.store_path() == (tmp_path / "home" / "favourites.json").resolve()


def test_set_update_list_remove(store):
    assert fav.list_favourites() == []
    f = fav.set_favourite(EID, experiment_name="Heart Binary", genome_id=GID, label="paper-heart",
                          tags=["Exp1", "exp1", "paper network"])
    assert f["experiment_id"] == EID and f["genome_id"] == GID and f["tags"] == ["exp1", "paper-network"]
    # an update keeps the fields it does not name, and the added time
    g = fav.set_favourite(EID, note="the AAAI Heart network")
    assert g["label"] == "paper-heart" and g["genome_id"] == GID and g["added_at"] == f["added_at"]
    assert g["note"] == "the AAAI Heart network"
    data = json.loads(store.read_text())
    assert data["schema"] == fav.SCHEMA and list(data["favourites"]) == [EID]
    assert [x["experiment_id"] for x in fav.list_favourites()] == [EID]
    assert fav.get_favourite(EID.upper())["label"] == "paper-heart"   # ids are normalised
    assert fav.remove_favourite(EID) is True and fav.remove_favourite(EID) is False
    assert fav.list_favourites() == []


def test_rejects_bad_ids_and_fields(store):
    with pytest.raises(fav.FavouriteError):
        fav.set_favourite("not-a-uuid")
    with pytest.raises(fav.FavouriteError):
        fav.set_favourite(EID, genome_id="nope")
    with pytest.raises(fav.FavouriteError):
        fav.set_favourite(EID, colour="gold")
    assert not store.exists()


@pytest.fixture
def client(store, monkeypatch):
    from fastapi.testclient import TestClient

    from explaneat.api.app import create_app

    monkeypatch.setenv("EXPLANEAT_MARK_ORPHANS", "0")
    monkeypatch.delenv("EXPLANEAT_READ_ONLY", raising=False)
    return TestClient(create_app())


def test_routes(client):
    assert client.get("/api/favourites").json()["favourites"] == []
    r = client.put(f"/api/favourites/{EID}", json={"experiment_name": "Heart Binary", "genome_id": GID,
                                                    "label": "paper-heart", "tags": ["exp1"]})
    assert r.status_code == 200, r.text
    assert r.json()["label"] == "paper-heart"
    favs = client.get("/api/favourites").json()["favourites"]
    assert [f["experiment_id"] for f in favs] == [EID] and favs[0]["tags"] == ["exp1"]
    assert client.put("/api/favourites/nope", json={}).status_code == 400
    assert client.delete(f"/api/favourites/{EID}").status_code == 200
    assert client.delete(f"/api/favourites/{EID}").status_code == 404


def test_read_only_blocks_writes(store, monkeypatch):
    from fastapi.testclient import TestClient

    from explaneat.api.app import create_app

    monkeypatch.setenv("EXPLANEAT_MARK_ORPHANS", "0")
    monkeypatch.setenv("EXPLANEAT_READ_ONLY", "1")
    c = TestClient(create_app())
    assert c.get("/api/favourites").status_code == 200
    assert c.put(f"/api/favourites/{EID}", json={}).status_code == 403
    assert not store.exists()
