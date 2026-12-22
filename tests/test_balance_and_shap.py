from src.explain import explain_model
from src.generate_data import make_customers
from src.train import TARGET, build_model


def test_smoteenn_only_changes_training_rows():
    frame = make_customers(800, 3)
    X, y = frame.drop(columns=["customer_id", TARGET]), frame[TARGET]
    model = build_model(frame, balance=True)
    assert "balance" in model.named_steps
    model.fit(X.iloc[:600], y.iloc[:600])
    # Predicting never resamples: one probability per test customer.
    assert len(model.predict_proba(X.iloc[600:])) == 200


def test_shap_outputs_written(tmp_path):
    frame = make_customers(800, 5)
    X, y = frame.drop(columns=["customer_id", TARGET]), frame[TARGET]
    model = build_model(frame)
    model.fit(X.iloc[:600], y.iloc[:600])
    importance = explain_model(model, X.iloc[600:], tmp_path)
    assert not importance.empty
    for name in ["shap_summary.png", "shap_importance.csv",
                 "shap_top_customer.png", "shap_top_customer.csv"]:
        assert (tmp_path / name).exists()
