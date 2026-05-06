import numpy as np


ORIGINAL_SIMPLE_VARIANT = "sin"
TOY_SIMPLE_VARIANT = "linear"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _simulate_original_factual(
    num_patients,
    alpha=1.0,
    beta0=0.5,
    beta1=0.5,
    beta2=0.3,
):
    x0 = np.random.normal(0.0, 1.0, size=num_patients)
    a0 = np.random.binomial(1, sigmoid(alpha * x0)).astype(float)
    e1 = np.random.normal(0.0, np.sqrt(0.1), size=num_patients)
    x1 = 0.5 * x0 + 1.0 * a0 + e1
    a1 = np.random.binomial(1, sigmoid(beta0 * x0 + beta1 * x1 + beta2 * a0)).astype(float)
    ey = np.random.normal(0.0, np.sqrt(0.1), size=num_patients)
    y = np.sin(x1) + 0.5 * a0 + 1.5 * a1 + a0 * a1 + ey
    return {"x0": x0, "a0": a0, "x1": x1, "a1": a1, "y": y, "e1": e1, "ey": ey}


def _compute_original_counterfactuals(
    x0,
    e1,
    ey,
    alpha=1.0,
    beta0=0.5,
    beta1=0.5,
    beta2=0.3,
):
    del alpha, beta0, beta1, beta2
    num_patients = x0.shape[0]
    x1_cf = np.zeros((num_patients, 2), dtype=float)
    for a0 in range(2):
        x1_cf[:, a0] = 0.5 * x0 + 1.0 * float(a0) + e1

    y_cf = np.zeros((num_patients, 2, 2), dtype=float)
    for a0 in range(2):
        for a1 in range(2):
            y_cf[:, a0, a1] = np.sin(x1_cf[:, a0]) + 0.5 * float(a0) + 1.5 * float(a1) + float(a0) * float(a1) + ey
    return {"x1_cf": x1_cf, "y_cf": y_cf}


def _simulate_toy_factual(
    num_patients,
    a0_intercept=-0.5,
    a0_x0_coef=1.5,
    x1_x0_coef=0.6,
    x1_a0_coef=1.2,
    a1_intercept=-0.5,
    a1_x1_coef=1.2,
    y_x0_coef=1.0,
    y_x1_coef=0.8,
    y_a0_coef=1.5,
    y_a1_coef=2.0,
    y_interaction_coef=0.5,
):
    x0 = np.random.normal(0.0, np.sqrt(0.5), size=num_patients)
    a0 = np.random.binomial(1, sigmoid(a0_intercept + a0_x0_coef * x0)).astype(float)
    e1 = np.random.normal(0.0, np.sqrt(0.5), size=num_patients)
    x1 = x1_x0_coef * x0 + x1_a0_coef * a0 + e1
    a1 = np.random.binomial(1, sigmoid(a1_intercept + a1_x1_coef * x1)).astype(float)
    ey = np.random.normal(0.0, np.sqrt(0.5), size=num_patients)
    y = y_x0_coef * x0 + y_x1_coef * x1 + y_a0_coef * a0 + y_a1_coef * a1 + y_interaction_coef * a0 * a1 + ey
    return {"x0": x0, "a0": a0, "x1": x1, "a1": a1, "y": y, "e1": e1, "ey": ey}


def _compute_toy_counterfactuals(
    x0,
    e1,
    ey,
    a0_intercept=-0.5,
    a0_x0_coef=1.5,
    x1_x0_coef=0.6,
    x1_a0_coef=1.2,
    a1_intercept=-0.5,
    a1_x1_coef=1.2,
    y_x0_coef=1.0,
    y_x1_coef=0.8,
    y_a0_coef=1.5,
    y_a1_coef=2.0,
    y_interaction_coef=0.5,
):
    del a0_intercept, a0_x0_coef, a1_intercept, a1_x1_coef
    num_patients = x0.shape[0]
    x1_cf = np.zeros((num_patients, 2), dtype=float)
    for a0 in range(2):
        x1_cf[:, a0] = x1_x0_coef * x0 + x1_a0_coef * float(a0) + e1

    y_cf = np.zeros((num_patients, 2, 2), dtype=float)
    for a0 in range(2):
        for a1 in range(2):
            y_cf[:, a0, a1] = (
                y_x0_coef * x0
                + y_x1_coef * x1_cf[:, a0]
                + y_a0_coef * float(a0)
                + y_a1_coef * float(a1)
                + y_interaction_coef * float(a0) * float(a1)
                + ey
            )
    return {"x1_cf": x1_cf, "y_cf": y_cf}


def simulate_simple_factual(num_patients, variant=ORIGINAL_SIMPLE_VARIANT, seed=None, **kwargs):
    if seed is not None:
        np.random.seed(seed)

    if variant == ORIGINAL_SIMPLE_VARIANT:
        result = _simulate_original_factual(num_patients, **kwargs)
    elif variant == TOY_SIMPLE_VARIANT:
        result = _simulate_toy_factual(num_patients, **kwargs)
    else:
        raise ValueError(f"Unknown simple DGP variant: {variant}")

    return {
        **result,
        "variant": variant,
        "X0": result["x0"],
        "A0": result["a0"],
        "X1": result["x1"],
        "A1": result["a1"],
        "Y": result["y"],
        "E1": result["e1"],
        "EY": result["ey"],
    }


def compute_counterfactuals(x0, e1, ey, variant=ORIGINAL_SIMPLE_VARIANT, **kwargs):
    if variant == ORIGINAL_SIMPLE_VARIANT:
        result = _compute_original_counterfactuals(x0, e1, ey, **kwargs)
    elif variant == TOY_SIMPLE_VARIANT:
        result = _compute_toy_counterfactuals(x0, e1, ey, **kwargs)
    else:
        raise ValueError(f"Unknown simple DGP variant: {variant}")

    return {
        **result,
        "variant": variant,
        "X1_cf": result["x1_cf"],
        "Y_cf": result["y_cf"],
    }
