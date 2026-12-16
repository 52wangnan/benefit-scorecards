"""Cross-fitted doubly robust (AIPW) pseudo-outcomes and simple CATE baselines."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold


def is_binary(y):
    return set(np.unique(y)) <= {0.0, 1.0}


def _outcome_model(binary, seed, max_iter=150):
    if binary:
        return HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=50, random_state=seed)
    return HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=50, random_state=seed)


def _pred(m, X, binary):
    return m.predict_proba(X)[:, 1] if binary else m.predict(X)


def aipw_scores(X, T, Y, e=None, folds=3, seed=0, clip=0.02, return_parts=False):
    """phi_i = mu1 - mu0 + T(Y-mu1)/e - (1-T)(Y-mu0)/(1-e), nuisances cross-fitted.
    e: known propensity (scalar, RCT) or None -> estimated by logistic regression."""
    n = len(Y); binary = is_binary(Y)
    mu1 = np.zeros(n); mu0 = np.zeros(n); ps = np.zeros(n)
    for a, b in KFold(folds, shuffle=True, random_state=seed).split(X):
        m1 = _outcome_model(binary, seed).fit(X[a][T[a] == 1], Y[a][T[a] == 1])
        m0 = _outcome_model(binary, seed).fit(X[a][T[a] == 0], Y[a][T[a] == 0])
        mu1[b] = _pred(m1, X[b], binary); mu0[b] = _pred(m0, X[b], binary)
        if e is None:
            mu, sd = X[a].mean(0), X[a].std(0) + 1e-9
            lr = LogisticRegression(max_iter=2000, C=1.0).fit((X[a] - mu) / sd, T[a])
            ps[b] = lr.predict_proba((X[b] - mu) / sd)[:, 1]
        else:
            ps[b] = e
    ps = np.clip(ps, clip, 1 - clip)
    phi = mu1 - mu0 + T * (Y - mu1) / ps - (1 - T) * (Y - mu0) / (1 - ps)
    if return_parts:
        return phi, dict(mu1=mu1, mu0=mu0, e=ps)
    return phi


# ------------------------------------------------------------------ black-box learners
def t_learner(Xtr, Ttr, Ytr, Xte, seed=0):
    binary = is_binary(Ytr)
    m1 = _outcome_model(binary, seed).fit(Xtr[Ttr == 1], Ytr[Ttr == 1])
    m0 = _outcome_model(binary, seed).fit(Xtr[Ttr == 0], Ytr[Ttr == 0])
    return _pred(m1, Xte, binary) - _pred(m0, Xte, binary)


def x_learner(Xtr, Ttr, Ytr, Xte, seed=0, e=None):
    binary = is_binary(Ytr)
    m1 = _outcome_model(binary, seed).fit(Xtr[Ttr == 1], Ytr[Ttr == 1])
    m0 = _outcome_model(binary, seed).fit(Xtr[Ttr == 0], Ytr[Ttr == 0])
    d1 = Ytr[Ttr == 1] - _pred(m0, Xtr[Ttr == 1], binary)
    d0 = _pred(m1, Xtr[Ttr == 0], binary) - Ytr[Ttr == 0]
    g1 = _outcome_model(False, seed).fit(Xtr[Ttr == 1], d1)
    g0 = _outcome_model(False, seed).fit(Xtr[Ttr == 0], d0)
    if e is None:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        ps = LogisticRegression(max_iter=2000).fit((Xtr - mu) / sd, Ttr).predict_proba((Xte - mu) / sd)[:, 1]
    else:
        ps = np.full(len(Xte), e)
    return ps * g0.predict(Xte) + (1 - ps) * g1.predict(Xte)


def dr_learner(Xtr, phi_tr, Xte, seed=0):
    return _outcome_model(False, seed, max_iter=100).fit(Xtr, phi_tr).predict(Xte)


def causal_forest(Xtr, Ttr, Ytr, Xte, seed=0):
    from econml.dml import CausalForestDML
    binary = is_binary(Ytr)
    cf = CausalForestDML(model_y=_outcome_model(False, seed, 100), model_t=HistGradientBoostingClassifier(
        max_iter=50, random_state=seed), discrete_treatment=True, n_estimators=200, min_samples_leaf=20,
        n_jobs=1, random_state=seed, cv=3)
    cf.fit(Ytr, Ttr, X=Xtr)
    return cf.effect(Xte).ravel()
