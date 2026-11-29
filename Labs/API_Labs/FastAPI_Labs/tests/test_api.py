import pytest
from fastapi.testclient import TestClient

from data import SPECIES, load_data, split_data
from main import MAX_BATCH, app
from train import METRICS_PATH

SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
VERSICOLOR = {"sepal_length": 6.0, "sepal_width": 2.7, "petal_length": 4.2, "petal_width": 1.3}
VIRGINICA = {"sepal_length": 7.7, "sepal_width": 3.0, "petal_length": 6.1, "petal_width": 2.3}


@pytest.fixture(scope="module")
def client():
    # Context manager runs the lifespan, which loads the model.
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json() == {"status": "healthy"}


@pytest.mark.parametrize(
    "flower, expected",
    [(SETOSA, 0), (VERSICOLOR, 1), (VIRGINICA, 2)],
)
def test_predict_each_species(client, flower, expected):
    r = client.post("/predict", json=flower)
    assert r.status_code == 200
    body = r.json()
    assert body["response"] == expected
    assert body["species"] == SPECIES[expected]
    assert 0 < body["confidence"] <= 1


def test_field_order_does_not_matter(client):
    # JSON key order must not change the prediction (features are mapped by name).
    reordered = dict(reversed(list(VIRGINICA.items())))
    assert client.post("/predict", json=reordered).json()["response"] == 2


def test_string_numbers_are_coerced(client):
    flower = {k: str(v) for k, v in SETOSA.items()}
    assert client.post("/predict", json=flower).json()["species"] == "setosa"


@pytest.mark.parametrize(
    "bad",
    [
        {**SETOSA, "petal_length": -1.0},      # negative
        {**SETOSA, "petal_width": 0},          # zero
        {**SETOSA, "sepal_length": 51},        # too large (likely mm)
        {**SETOSA, "sepal_width": "wide"},     # not a number
        {k: v for k, v in SETOSA.items() if k != "petal_width"},  # missing field
    ],
)
def test_invalid_input_returns_422(client, bad):
    assert client.post("/predict", json=bad).status_code == 422


def test_batch_predict(client):
    r = client.post("/predict/batch", json={"flowers": [SETOSA, VERSICOLOR, VIRGINICA]})
    assert r.status_code == 200
    assert [p["species"] for p in r.json()["predictions"]] == SPECIES


def test_batch_matches_single(client):
    single = client.post("/predict", json=VERSICOLOR).json()
    batch = client.post("/predict/batch", json={"flowers": [VERSICOLOR]}).json()
    assert batch["predictions"][0] == single


@pytest.mark.parametrize("n", [0, MAX_BATCH + 1])
def test_batch_size_limits(client, n):
    r = client.post("/predict/batch", json={"flowers": [SETOSA] * n})
    assert r.status_code == 422


def test_model_info(client):
    if not METRICS_PATH.exists():
        pytest.skip("run train.py first")
    info = client.get("/model/info").json()
    assert info["test_accuracy"] >= 0.9
    assert set(SPECIES) <= set(info["per_class"])


def test_model_accuracy_on_test_split():
    # Guard against a bad retrain: model must stay accurate on held-out data.
    from predict import predict_data

    X, y = load_data()
    _, X_test, _, y_test = split_data(X, y)
    acc = (predict_data(X_test) == y_test).mean()
    assert acc >= 0.9


def test_split_is_stratified():
    X, y = load_data()
    _, _, y_train, y_test = split_data(X, y)
    for cls in range(3):
        assert (y_test == cls).sum() == 15
        assert (y_train == cls).sum() == 35
