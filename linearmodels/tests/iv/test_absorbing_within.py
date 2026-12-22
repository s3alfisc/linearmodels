"""
AbsorbingLS using within against the default algorithm

The default method, "auto", absorbs the variables using pyhdfe if the model is not
weighted and all of the absorbed variables are categorical, and using LSMR otherwise.
The results have to be the same when the variables are absorbed using within, which is
an optional dependency.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from linearmodels.iv.absorbing import AbsorbingLS, Interaction
from linearmodels.shared.utility import AttrDict

pytest.importorskip("within")

NOBS = 2000


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(20261222)
    cats = pd.DataFrame(
        {
            name: pd.Categorical(rng.integers(0, size, NOBS))
            for name, size in (("c0", 100), ("c1", 40), ("c2", 5), ("c3", 4))
        }
    )
    cont = pd.DataFrame(rng.standard_normal((NOBS, 2)), columns=["z0", "z1"])
    codes = cats.apply(lambda col: col.cat.codes).to_numpy(float)
    # Correlated with all of the absorbed variables, so that absorbing them matters
    absorbed = codes @ [0.02, 0.05, 0.4, 0.5] + cont.sum(axis=1).to_numpy()
    absorbed += 0.1 * codes[:, 1] * cont["z0"].to_numpy()
    x = pd.DataFrame(rng.standard_normal((NOBS, 2)), columns=["x0", "x1"])
    x = x.add(absorbed, axis=0)
    y = pd.Series(x.sum(axis=1) + 2 * absorbed + rng.standard_normal(NOBS), name="y")
    weights = pd.Series(rng.uniform(0.2, 3.0, NOBS), name="w")
    return AttrDict(y=y, x=x, cats=cats, cont=cont, weights=weights)


# The variables that are absorbed, which use every form that AbsorbingLS accepts
MODELS = {
    "one-way": lambda d: {"absorb": d.cats[["c0"]]},
    "two-way": lambda d: {"absorb": d.cats[["c0", "c1"]]},
    "four-way": lambda d: {"absorb": d.cats},
    "continuous": lambda d: {"absorb": d.cont},
    "effects-continuous": lambda d: {
        "absorb": pd.concat([d.cats[["c0", "c1"]], d.cont], axis=1)
    },
    "absorb-interaction": lambda d: {"absorb": Interaction(d.cats[["c0"]], d.cont)},
    "category-product": lambda d: {
        "absorb": d.cats[["c0"]],
        "interactions": Interaction(cat=d.cats[["c2", "c3"]]),
    },
    "slopes": lambda d: {
        "absorb": d.cats[["c0", "c1"]],
        "interactions": Interaction(d.cats[["c1"]], d.cont[["z0"]]),
    },
    "slopes-only": lambda d: {
        "interactions": Interaction(d.cats[["c1"]], d.cont[["z0"]])
    },
    "many-interactions": lambda d: {
        "absorb": d.cats[["c0"]],
        "interactions": [
            pd.concat([d.cats[["c2", "c3"]], d.cont], axis=1),
            Interaction(d.cats[["c1"]], d.cont[["z1"]]),
        ],
    },
}


def assert_same_results(res, expected):
    assert res.df_model == expected.df_model
    assert res.df_resid == expected.df_resid
    for name in ("params", "cov", "resids", "wresids", "absorbed_effects"):
        value = getattr(expected, name).to_numpy()
        # Relative to the largest value, since the algorithms have absolute errors
        atol = 1e-6 * np.abs(value).max()
        assert_allclose(getattr(res, name), value, rtol=0, atol=atol, err_msg=name)
    for name in ("rsquared", "absorbed_rsquared", "s2"):
        value = getattr(expected, name)
        assert_allclose(getattr(res, name), value, rtol=1e-6, err_msg=name)


@pytest.mark.parametrize("cov_type", ["unadjusted", "robust", "clustered"])
@pytest.mark.parametrize("constant", [False, True], ids=["no-constant", "constant"])
@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.parametrize("model", list(MODELS))
def test_within_matches_default(data, model, weighted, constant, cov_type):
    x = data.x.assign(const=1.0) if constant else data.x
    weights = data.weights if weighted else None
    mod = AbsorbingLS(data.y, x, weights=weights, **MODELS[model](data))
    fit_options = {"cov_type": cov_type, "debiased": True}
    if cov_type == "clustered":
        fit_options["clusters"] = data.cats["c1"].cat.codes
    expected = mod.fit(**fit_options)
    res = mod.fit(method="within", **fit_options)
    assert_same_results(res, expected)
