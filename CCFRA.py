"""CCFRA 框架及其直接调用的方法。

来源：
    AN1/experiment61a_move_four_metrics.py 中 method=='CCFRA' 的交叉拟合与概率混合。
    AN1/experiment53_move_residual_ablation.py 的 fit_rf。
    AN1/exp05lib.py 的 make_forest、fit_model。
    AN1/experiment03.py 的 class_balanced_weights。
    AN1/experiment20.py 的 correction_objective、fit_corrector、align_proba。
"""
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

LABELS = np.array(["gesticulate", "greetings", "lift", "run", "walk"])
REGULARIZATION = 1.0
PROBA_EPS = 1e-6
OPT_OPTIONS = dict(maxiter=1000, gtol=1e-8, ftol=1e-12)


def class_balanced_weights(labels: np.ndarray) -> np.ndarray:
    weights = np.zeros(len(labels), dtype=np.float64)
    classes = pd.unique(labels)
    if len(classes) == 0:
        return weights
    share = 1.0 / float(len(classes))
    for label in classes:
        index = np.flatnonzero(labels == label)
        weights[index] = share / float(len(index))
    return weights


def make_forest(seed: int, rf_params: dict) -> RandomForestClassifier:
    params = dict(rf_params)
    params["random_state"] = int(seed)
    params["n_jobs"] = 1
    return RandomForestClassifier(**params)


def fit_model(x_source, y_source, x_target, y_target, seed, rf_params):
    source_w = class_balanced_weights(y_source)
    if len(y_target) == 0:
        x_train, y_train, weights = x_source, y_source, source_w
        target_w = np.zeros(0, dtype=np.float64)
    else:
        target_w = class_balanced_weights(y_target)
        x_train = np.vstack([x_source, x_target])
        y_train = np.concatenate([y_source, y_target])
        weights = np.concatenate([source_w, target_w])
    model = make_forest(seed, rf_params)
    started = time.perf_counter()
    model.fit(x_train, y_train, sample_weight=weights)
    return model, float(weights[: len(y_source)].sum()), float(target_w.sum()) if len(target_w) else 0.0, time.perf_counter() - started


def fit_rf(ctx, fold, X, y, seed):
    model, sm, tm, elapsed = fit_model(fold["xs"], fold["ys"], X, y, int(seed), ctx["rf"])
    if not np.isclose(sm, 1) or not np.isclose(tm, int(len(y) > 0)):
        raise RuntimeError("Unexpected source/target mass")
    return model, float(elapsed)


def correction_objective(theta, design, offset, onehot, weights):
    coef = theta.reshape(design.shape[1], len(LABELS))
    logits = offset + design @ coef
    yi = onehot.argmax(axis=1)
    nll = np.sum(weights * (logsumexp(logits, axis=1) - logits[np.arange(len(yi)), yi]))
    grad = design.T @ ((softmax(logits, axis=1) - onehot) * weights[:, None]) + REGULARIZATION * coef
    return float(nll + REGULARIZATION / 2 * np.sum(coef ** 2)), grad.ravel()


def fit_corrector(ztrain, ytrain, ztest, ptrain, ptest, predictor, weight_function):
    if predictor == "BiasCorrection":
        design, design_test = np.ones((len(ztrain), 1)), np.ones((len(ztest), 1))
    elif predictor == "FeatureResidual":
        design = np.column_stack([ztrain, np.ones(len(ztrain))])
        design_test = np.column_stack([ztest, np.ones(len(ztest))])
    else:
        raise ValueError(predictor)
    train_offset = np.log(np.clip(ptrain, PROBA_EPS, 1))
    test_offset = np.log(np.clip(ptest, PROBA_EPS, 1))
    yi = np.array([int(np.flatnonzero(LABELS == y)[0]) for y in ytrain])
    onehot = np.eye(len(LABELS))[yi]
    weights = weight_function(ytrain)
    if not np.isclose(weights.sum(), 1, atol=1e-12) or not np.isfinite(weights).all():
        raise ValueError("目标类别权重异常")
    initial = np.zeros(design.shape[1] * len(LABELS), dtype=np.float64)
    result = minimize(correction_objective, initial, args=(design, train_offset, onehot, weights),
                      jac=True, method="L-BFGS-B", options=OPT_OPTIONS)
    probabilities = softmax(test_offset + design_test @ result.x.reshape(design.shape[1], len(LABELS)), axis=1)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-10):
        raise ValueError("修正概率非法")
    return probabilities, dict(optimizer_success=bool(result.success), optimizer_message=str(result.message),
                               optimizer_iterations=int(result.nit), objective=float(result.fun),
                               coefficient_norm=float(np.linalg.norm(result.x)), n_parameters=len(result.x))


def align_proba(model, X):
    raw = model.predict_proba(X)
    p = np.zeros((len(X), len(LABELS)))
    for j, label in enumerate(model.classes_):
        index = np.flatnonzero(LABELS == str(label))
        if len(index) != 1:
            raise ValueError(f"未知RF类别 {label}")
        p[:, index[0]] = raw[:, j]
    if not np.allclose(p.sum(axis=1), 1, atol=1e-10):
        raise ValueError("RF概率对齐失败")
    return p


def ccfra(b, idx, seed, X, y, z, zt, pt, ctx, fold):
    """5 折 OOF 特征残差，再按 0.5*min(1, b/20) 做对数概率混合。"""
    if not b:
        return pt
    oof = np.empty((b, 5))
    seen = np.zeros(b, int)
    for tr, va in KFold(n_splits=min(5, b), shuffle=True, random_state=int(seed)).split(idx):
        fm, _ = fit_rf(ctx, fold, X[idx[tr]], y[idx[tr]], seed)
        oof[va] = align_proba(fm, X[idx[va]])
        seen[va] += 1
    assert np.all(seen == 1)
    raw, diag = fit_corrector(z[idx], y[idx], zt, oof, pt, "FeatureResidual", class_balanced_weights)
    if not diag["optimizer_success"]:
        raise RuntimeError("CCFRA residual optimizer failed")
    weight = 0.5 * min(1.0, b / 20.0)
    pp = softmax(
        (1 - weight) * np.log(np.clip(pt, PROBA_EPS, 1))
        + weight * np.log(np.maximum(raw, 1e-300)),
        axis=1,
    )
    return pp
