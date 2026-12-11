from functools import reduce
from typing import cast

import mudata as md
import numpy as np
import pytest
import scanpy as sc
from anndata import AnnData
from anndata.tests.helpers import assert_equal
from mudata import MuData
from scipy.sparse import csc_array, csr_array, csr_matrix, sparray, spmatrix

import muon as mu
from muon.pp import _sparse_csr_ptp


@pytest.fixture
def mdata() -> MuData:
    return MuData(
        {
            "mod1": AnnData(np.arange(0, 100, 0.1).reshape(-1, 10)),
            "mod2": AnnData(np.arange(101, 2101, 1).reshape(-1, 20)),
        }
    )


def test_filter_obs_adata(mdata: MuData, rng: np.random.Generator) -> None:
    ad = mdata["mod1"]
    sub = rng.binomial(1, 0.5, ad.n_obs).astype(bool)
    mu.pp.filter_obs(ad, sub)
    assert ad.n_obs == sub.sum()


def test_filter_obs_mdata(mdata: MuData, rng: np.random.Generator) -> None:
    md = mdata.copy()
    sub = rng.binomial(1, 0.5, md.n_obs).astype(bool)
    mu.pp.filter_obs(md, sub)
    assert md.n_obs == sub.sum()
    assert md["mod1"].n_obs == mdata.obsm["mod1"][sub].sum()  # type:ignore[union-attr]
    assert md["mod2"].n_obs == mdata.obsm["mod2"][sub].sum()  # type:ignore[union-attr]


def test_filter_obs_mdata_consecutive(mdata: MuData, rng: np.random.Generator) -> None:
    mdata.obs["condition1"] = rng.normal(size=mdata.n_obs)
    mdata.obs["condition2"] = rng.normal(size=mdata.n_obs, scale=2)
    total_sub = np.sum((mdata.obs["condition1"] > 0) * (mdata.obs["condition2"] > 0))
    mu.pp.filter_obs(mdata, "condition1", lambda x: x > 0)
    mu.pp.filter_obs(mdata, "condition2", lambda x: x > 0)
    assert mdata.n_obs == total_sub


def test_filter_obs_mdata_consecutive_ragged(mdata: MuData, rng: np.random.Generator) -> None:
    # It should also work if data is missing in some modalities
    mod1_discard = rng.choice(range(mdata["mod1"].n_obs), size=3, replace=False)
    mod1_keep = [i for i in range(mdata["mod1"].n_obs) if i not in mod1_discard]
    md = MuData({"mod1": mdata["mod1"][mod1_keep, :].copy(), "mod2": mdata["mod2"]})

    md.obs["condition1"] = rng.normal(size=md.n_obs)
    md.obs["condition2"] = rng.normal(size=md.n_obs, scale=2)
    total_sub = np.sum((md.obs["condition1"] > 0) * (md.obs["condition2"] > 0))
    mu.pp.filter_obs(md, "condition1", lambda x: x > 0)
    mu.pp.filter_obs(md, "condition2", lambda x: x > 0)
    assert md.n_obs == total_sub


def test_filter_obs_adata_backed(mdata: MuData, rng: np.random.Generator, filepath_h5mu: str) -> None:
    mdata.write(filepath_h5mu)
    mdata_ = md.read_h5mu(filepath_h5mu, backed="r")
    assert list(mdata_.mod.keys()) == ["mod1", "mod2"]

    # When backed, in-place filtering should throw a warning
    with pytest.warns(UserWarning, match="object is backed."):
        sub = rng.binomial(1, 0.5, mdata_.mod["mod1"].n_obs).astype(bool)
        print("Sub:\t", len(sub))
        print("Size:\t", mdata_.mod["mod1"].n_obs)
        mu.pp.filter_obs(mdata_.mod["mod1"], sub)


def test_filter_obs_adata_view(mdata: MuData, rng: np.random.Generator) -> None:
    pov = rng.binomial(1, 0.4, mdata.mod["mod1"].n_obs).astype(bool)
    view = mdata.mod["mod1"][pov, :]
    # When backed, in-place filtering should throw an error
    with pytest.raises(ValueError, match="does not operate on views."):
        sub = rng.binomial(1, 0.5, view.n_obs).astype(bool)
        mu.pp.filter_obs(view, sub)


def test_filter_obs_with_obsm_obsp(pbmc3k_processed: AnnData) -> None:
    A = pbmc3k_processed[:500,].copy()
    B = pbmc3k_processed[500:,].copy()
    A_subset = A[A.obs["louvain"] == "B cells"].copy()
    B_subset = B[B.obs["louvain"] == "B cells"].copy()
    mdata = mu.MuData({"A": A, "B": B}, axis=1)
    mdata.pull_obs("louvain")  # type:ignore[arg-type]
    mu.pp.filter_obs(mdata, "louvain", lambda x: x == "B cells")
    assert mdata["B"].n_obs == B_subset.n_obs
    assert mdata["A"].obs["louvain"].unique() == "B cells"
    assert B.n_obs == B_subset.n_obs
    assert A.obs["louvain"].unique() == "B cells"
    assert_equal(mdata["A"], A_subset)
    assert_equal(mdata["B"], B_subset)


def test_filter_obs_with_obsm_obsp_explicit(mdata: MuData, rng: np.random.Generator) -> None:
    mdata["mod1"].obsm["X_normal"] = rng.normal(size=(mdata["mod1"].n_obs, 10))
    mdata["mod2"].obsm["X_normal"] = rng.normal(size=(mdata["mod2"].n_obs, 10))
    mdata.obsm["X_normal"] = rng.normal(size=(mdata.n_obs, 10))
    selection: np.ndarray[tuple[int], np.dtype[np.bool]] = mdata.obsm["X_normal"].sum(axis=1) > 0  # type:ignore[union-attr,assignment]

    mdata["mod1"].obsp["connectivities"] = rng.normal(size=(mdata["mod1"].n_obs, mdata["mod1"].n_obs))
    mdata["mod2"].obsp["connectivities"] = rng.normal(size=(mdata["mod2"].n_obs, mdata["mod2"].n_obs))
    mdata.obsp["connectivities"] = rng.normal(size=(mdata.n_obs, mdata.n_obs))

    mu.pp.filter_obs(mdata, selection)
    assert mdata.n_obs == selection.sum()


def test_filter_obs_anndata(mdata: MuData, rng: np.random.Generator) -> None:
    adata = cast(AnnData, mdata["mod1"])
    adata.layers["X2"] = adata.X**2  # type:ignore[operator]

    adata.obsm["X_normal"] = rng.normal(size=(adata.n_obs, 10))
    selection: np.ndarray[tuple[int], np.dtype[np.bool]] = adata.obsm["X_normal"].sum(axis=1) > 0  # type:ignore[union-attr,assignment,attr-defined]

    adata.obsp["connectivities"] = rng.normal(size=(adata.n_obs, adata.n_obs))

    mu.pp.filter_obs(adata, selection)
    assert adata.n_obs == selection.sum()


def test_filter_var_adata(mdata: MuData, rng: np.random.Generator) -> None:
    ad = mdata["mod1"]
    sub = rng.binomial(1, 0.5, ad.n_vars).astype(bool)
    mu.pp.filter_var(ad, sub)
    assert ad.n_vars == sub.sum()


def test_filter_var_mdata(mdata: MuData, rng: np.random.Generator) -> None:
    sub = rng.binomial(1, 0.5, mdata.n_vars).astype(bool)
    sub_mod1 = mdata.varm["mod1"][sub].sum()  # type:ignore[union-attr]
    sub_mod2 = mdata.varm["mod2"][sub].sum()  # type:ignore[union-attr]
    mu.pp.filter_var(mdata, sub)
    assert mdata.n_vars == sub.sum()
    assert mdata["mod1"].n_vars == sub_mod1
    assert mdata["mod2"].n_vars == sub_mod2


def test_filter_var_mdata_consecutive(mdata: MuData, rng: np.random.Generator) -> None:
    mdata.var["condition1"] = rng.normal(size=mdata.n_var)
    mdata.var["condition2"] = rng.normal(size=mdata.n_var, scale=2)
    total_sub = np.sum((mdata.var["condition1"] > 0) * (mdata.var["condition2"] > 0))
    mu.pp.filter_var(mdata, "condition1", lambda x: x > 0)
    mu.pp.filter_var(mdata, "condition2", lambda x: x > 0)
    assert mdata.n_var == total_sub


def test_filter_var_adata_backed(mdata: MuData, rng: np.random.Generator, filepath_h5mu: str) -> None:
    mdata.write(filepath_h5mu)
    mdata_ = md.read_h5mu(filepath_h5mu, backed="r")
    assert list(mdata_.mod.keys()) == ["mod1", "mod2"]

    # When backed, in-place filtering should throw a warning
    with pytest.warns(UserWarning, match="object is backed."):
        sub = rng.binomial(1, 0.5, mdata_.mod["mod1"].n_vars).astype(bool)
        print("Sub:\t", len(sub))
        print("Size:\t", mdata_.mod["mod1"].n_vars)
        mu.pp.filter_var(mdata_.mod["mod1"], sub)


def test_filter_var_adata_view(mdata: MuData, rng: np.random.Generator) -> None:
    pov = rng.binomial(1, 0.4, mdata.mod["mod1"].n_obs).astype(bool)
    view = mdata.mod["mod1"][pov, :]
    # When given a view, in-place filtering should throw an error
    with pytest.raises(ValueError, match="does not operate on views."):
        sub = rng.binomial(1, 0.5, view.n_vars).astype(bool)
        mu.pp.filter_var(view, sub)


def test_filter_var_with_varm_varp(pbmc3k_processed: AnnData, rng: np.random.Generator) -> None:
    A = pbmc3k_processed[:, :500].copy()
    B = pbmc3k_processed[:, 500:].copy()
    A_var_sel = rng.choice(np.array([0, 1]), size=A.n_vars, replace=True)
    B_var_sel = rng.choice(np.array([0, 1]), size=B.n_vars, replace=True)
    A.var["sel"] = A_var_sel
    B.var["sel"] = B_var_sel
    A_subset = A[:, A_var_sel == 1].copy()
    B_subset = B[:, B_var_sel == 1].copy()
    mdata = mu.MuData({"A": A, "B": B})
    mdata.pull_var("sel")  # type:ignore[arg-type]
    mu.pp.filter_var(mdata, "sel", lambda y: y == 1)
    assert mdata.shape[1] == int(np.sum(A_var_sel) + np.sum(B_var_sel))
    assert_equal(mdata["A"], A_subset)
    assert_equal(mdata["B"], B_subset)


@pytest.mark.parametrize("empty_X", [False, True])
def test_filter_intersect_obs(mdata: MuData, rng: np.random.Generator, empty_X: bool) -> None:
    modalities = {}
    for mod, modality in mdata.mod.items():
        mod_obs_names = [f"obs{i + 1}" for i in range(modality.n_obs)]
        for obs in rng.choice(range(modality.n_obs), size=modality.n_obs // 10, replace=False):
            mod_obs_names[obs] = f"{mod}_" + str(mod_obs_names[obs])

        modalities[mod] = modality.copy()
        if empty_X:
            modalities[mod].X = None
        modalities[mod].obs_names = mod_obs_names

    mdata = MuData(modalities)

    common_obs = reduce(lambda a, b: a.intersection(b), [adata.obs_names for adata in mdata.mod.values()])

    mu.pp.intersect_obs(mdata)
    assert mdata.n_obs == len(common_obs)
    assert all(mdata.obs_names == common_obs)


@pytest.mark.parametrize("sparse_cls", [csr_array, csr_matrix])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64, np.uint8])
def test_sparse_csr_ptp_matches_dense(sparse_cls: type[csr_array | csr_matrix], dtype: type[np.number]) -> None:
    if np.issubdtype(dtype, np.unsignedinteger):
        dense = np.array([[0, 2, 5, 0, 0], [4, 0, 10, 0, 7], [0, 10, 8, 0, 1]], dtype=dtype)
    else:
        dense = np.array([[0, 2, 5, -10, 0, 0], [4, 0, 10, -3, 0, -5], [0, 10, 8, -7, 0, 0]], dtype=dtype)
    X = sparse_cls(dense)
    np.testing.assert_array_equal(_sparse_csr_ptp(X), np.ptp(dense, axis=0))


def test_sparse_csr_ptp_edge_cases() -> None:
    # More columns than nnz (previously read out-of-bounds from X.data)
    wide = np.zeros((3, 100), dtype=np.float64)
    wide[0, 99] = 7.0
    wide[2, 50] = -4.0
    np.testing.assert_array_equal(_sparse_csr_ptp(csr_array(wide)), np.ptp(wide, axis=0))

    # Non-canonical CSR with duplicate (row, col) entries
    dup = csr_array((np.array([2.0, 3.0, 1.0]), np.array([0, 0, 0]), np.array([0, 2, 3])), shape=(2, 2))
    assert not dup.has_canonical_format
    np.testing.assert_array_equal(_sparse_csr_ptp(dup), np.ptp(dup.toarray(), axis=0))

    # NaN propagation matches np.ptp
    with_nan = np.array([[0.0, 1.0], [np.nan, 3.0]], dtype=np.float64)
    np.testing.assert_array_equal(_sparse_csr_ptp(csr_array(with_nan)), np.ptp(with_nan, axis=0))


def test_neighbors_converts_csc_to_csr_before_ptp(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    x1 = rng.poisson(0.5, size=(40, 12)).astype(np.float64)
    x2 = rng.poisson(0.5, size=(40, 15)).astype(np.float64)

    def make_mdata(fmt: type[csr_array | csc_array]) -> MuData:
        a1 = AnnData(fmt(x1))
        a2 = AnnData(fmt(x2))
        a1.var_names = [f"m1_{i}" for i in range(x1.shape[1])]
        a2.var_names = [f"m2_{i}" for i in range(x2.shape[1])]
        sc.pp.neighbors(a1, use_rep="X", n_neighbors=5, random_state=0)
        sc.pp.neighbors(a2, use_rep="X", n_neighbors=5, random_state=0)
        return MuData({"m1": a1, "m2": a2})

    seen_types: list[type] = []

    def checked_ptp(X: csr_matrix | csr_array) -> np.ndarray:
        seen_types.append(type(X))
        assert isinstance(X, csr_matrix | csr_array), f"Expected CSR matrix, got {type(X)}"
        return _sparse_csr_ptp(X)

    monkeypatch.setattr(mu.pp, "_sparse_csr_ptp", checked_ptp)

    mdata_csr = make_mdata(csr_array)
    mdata_csc = make_mdata(csc_array)
    mu.pp.neighbors(mdata_csr, n_neighbors=5, n_bandwidth_neighbors=5, n_multineighbors=10, random_state=0)
    mu.pp.neighbors(mdata_csc, n_neighbors=5, n_bandwidth_neighbors=5, n_multineighbors=10, random_state=0)

    assert len(seen_types) == 4
    for key in ("distances", "connectivities"):
        csc_mat = mdata_csc.obsp[key]
        csr_mat = mdata_csr.obsp[key]
        assert isinstance(csc_mat, spmatrix | sparray)
        assert isinstance(csr_mat, spmatrix | sparray)
        np.testing.assert_allclose(csc_mat.toarray(), csr_mat.toarray())
