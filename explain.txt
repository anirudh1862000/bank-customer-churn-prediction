from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def explain_model(pipeline, X_test: pd.DataFrame, output_dir: str | Path, max_rows: int = 2000) -> pd.DataFrame:
    """Explain the fitted XGBoost model with SHAP on holdout customers.

    Writes:
      shap_summary.png          - beeswarm of how each feature pushes churn risk up or down
      shap_importance.csv       - mean |SHAP| per feature (global importance)
      shap_top_customer.png     - waterfall for the highest-risk holdout customer
      shap_top_customer.csv     - that customer's feature contributions
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    prep = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    sample = X_test.iloc[:max_rows]
    features = prep.transform(sample)
    names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
    features = pd.DataFrame(np.asarray(features, dtype=float), columns=names, index=sample.index)

    explainer = shap.TreeExplainer(model)
    explanation = explainer(features)

    plt.figure()
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("What drives churn risk (SHAP, holdout customers)")
    plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    importance = (pd.DataFrame({"feature": names,
                                "mean_abs_shap": np.abs(explanation.values).mean(axis=0)})
                  .sort_values("mean_abs_shap", ascending=False))
    importance.to_csv(out / "shap_importance.csv", index=False)

    risk = model.predict_proba(features)[:, 1]
    top = int(np.argmax(risk))
    plt.figure()
    shap.plots.waterfall(explanation[top], max_display=12, show=False)
    plt.title(f"Why this customer is high risk (churn probability {risk[top]:.0%})")
    plt.tight_layout()
    plt.savefig(out / "shap_top_customer.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    (pd.DataFrame({"feature": names, "value": features.iloc[top].to_numpy(),
                   "shap_value": explanation.values[top]})
     .sort_values("shap_value", key=np.abs, ascending=False)
     .to_csv(out / "shap_top_customer.csv", index=False))
    return importance
