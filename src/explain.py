"""Exact independent-background linear SHAP, expressed in log-odds."""
import numpy as np
def linear_shap(pipeline, X, background_mean):
    """For a standardized linear model, phi_j = beta_j (z_j - E[z_j]).
    The model intercept plus background mean contribution is the baseline.
    This is interventional SHAP, not conditional SHAP; correlated features
    are not treated as conditionally dependent.
    """
    scaler=pipeline.named_steps["scale"]
    model=pipeline.named_steps["model"]
    z=scaler.transform(X)
    mean_z=(np.asarray(background_mean)-scaler.mean_)/scaler.scale_
    coef=model.coef_[0]
    return float(model.intercept_[0]+mean_z@coef), (z-mean_z)*coef
