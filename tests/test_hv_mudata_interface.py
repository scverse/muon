"""Tests for the HoloViews interface for MuData (``muon._hv``)."""

from collections.abc import Iterator
from types import ModuleType, SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData
from mudata import MuData

from muon import _hv


@pytest.fixture
def mdata() -> MuData:
    rng = np.random.default_rng(0)
    n = 30
    obs_names = [f"cell{i}" for i in range(n)]
    mods = {}
    for name, n_vars in (("mod1", 4), ("mod2", 3)):
        mod = AnnData(X=rng.normal(size=(n, n_vars)).astype("float32"))
        mod.obs_names = obs_names
        mod.var_names = [f"{name}_g{j}" for j in range(n_vars)]
        mod.obsm["umap"] = rng.normal(size=(n, 2))
        mods[name] = mod
    mdata = MuData(mods)
    mdata.obs["condition"] = pd.Categorical(rng.choice(["a", "b", "c"], size=n))
    mdata.obs["score"] = rng.normal(size=n)
    mdata.obsm["X_joint"] = rng.normal(size=(n, 2))
    mdata.obsm["umap"] = rng.normal(size=(n, 2))
    return mdata


@pytest.fixture
def hv() -> ModuleType:
    """HoloViews, with the hv-anndata interface registered."""
    hv = pytest.importorskip("holoviews")
    hv_anndata = pytest.importorskip("hv_anndata")
    hv_anndata.register()  # what `sc.pl.hv_init()` does for AnnData
    pytest.importorskip("bokeh")
    hv.extension("bokeh")
    return hv


@pytest.fixture
def scanpy_v2() -> Iterator[None]:
    """Activate scanpy's ScanpyV2Preview preset for the duration of a test."""
    if not hasattr(sc, "Preset"):
        pytest.skip("this scanpy version has no presets")
    old = sc.settings.preset
    try:
        sc.settings.preset = sc.Preset.ScanpyV2Preview
    except ImportError as e:
        pytest.skip(f"the preset needs optional dependencies: {e}")
    yield
    sc.settings.preset = old


# --- which preset is active? --------------------------------------------------------------------------


def test_default_preset_is_not_v2() -> None:
    assert not _hv._scanpy_preset_is_v2()


@pytest.mark.skipif(not hasattr(sc, "Preset"), reason="this scanpy version has no presets")
def test_preset_is_v2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sc, "settings", SimpleNamespace(preset=sc.Preset.ScanpyV2Preview))
    assert _hv._scanpy_preset_is_v2()


def test_scanpy_without_presets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(sc, "Preset", raising=False)
    assert not _hv._scanpy_preset_is_v2()


# --- reading a MuData ---------------------------------------------------------------------------------


def test_scatter(hv: ModuleType, mdata: MuData) -> None:
    from hv_anndata import A

    plot = hv.Scatter(mdata, A.obsm["X_joint"][0], [A.obsm["X_joint"][1]])
    assert len(plot) == mdata.n_obs
    np.testing.assert_allclose(plot.dimension_values(0), mdata.obsm["X_joint"][:, 0])  # type:ignore[arg-type]
    np.testing.assert_allclose(plot.dimension_values(1), mdata.obsm["X_joint"][:, 1])  # type:ignore[arg-type]


@pytest.mark.parametrize("column", ["condition", "score"])
def test_colour_by_obs_column(hv: ModuleType, mdata: MuData, column: str) -> None:
    from hv_anndata import A

    plot = hv.Scatter(mdata, A.obsm["X_joint"][0], [A.obsm["X_joint"][1], A.obs[column]])
    assert list(plot.dimension_values(2)) == list(mdata.obs[column])


def test_view_of_a_mudata(hv: ModuleType, mdata: MuData) -> None:
    from hv_anndata import A

    plot = hv.Scatter(mdata[:10], A.obsm["X_joint"][0], [A.obsm["X_joint"][1]])
    assert len(plot) == 10


def test_select(hv: ModuleType, mdata: MuData) -> None:
    from hv_anndata import A

    plot = hv.Scatter(mdata, A.obsm["X_joint"][0], [A.obsm["X_joint"][1], A.obs["condition"]])
    chosen = plot.select(**{repr(A.obs["condition"]): "a"})
    assert len(chosen) == int((mdata.obs["condition"] == "a").sum())


def test_renders_with_bokeh(hv: ModuleType, mdata: MuData) -> None:
    from hv_anndata import A

    pytest.importorskip("bokeh")
    hv.extension("bokeh")
    plot = hv.Scatter(mdata, A.obsm["X_joint"][0], [A.obsm["X_joint"][1], A.obs["score"]]).opts(
        backend="bokeh", color=A.obs["score"], colorbar=True
    )
    assert len(hv.render(plot, backend="bokeh").renderers) == 1


def test_anndata_still_works(hv: ModuleType, mdata: MuData) -> None:
    from hv_anndata import A

    plot = hv.Scatter(mdata["mod1"], A.X[:, "mod1_g0"], [A.X[:, "mod1_g1"]])
    assert len(plot) == mdata.n_obs


# --- scanpy's HoloViews plotting functions accept a MuData -------------------------------------------


def test_scanpy_scatter(hv: ModuleType, scanpy_v2: None, mdata: MuData) -> None:
    from hv_anndata import A

    plot = sc.pl.scatter(mdata, A.obsm["X_joint"][:, [0, 1]], color=A.obs["condition"])
    assert len(plot) == mdata.n_obs


def test_scanpy_umap(hv: ModuleType, scanpy_v2: None, mdata: MuData) -> None:
    from hv_anndata import A

    plot = sc.pl.umap(mdata, color=A.obs["score"])
    assert len(plot) == mdata.n_obs


# --- Muon's own plotting functions under the v2 preset ----------------------------------------------


def test_pl_embedding_v2(hv: ModuleType, scanpy_v2: None, mdata: MuData) -> None:
    import muon as mu

    plot = mu.pl.embedding(mdata, basis="mod1:umap", color="condition")
    assert isinstance(plot, hv.Scatter)
    np.testing.assert_allclose(plot.dimension_values(0), mdata.mod["mod1"].obsm["umap"][:, 0])  # type:ignore[arg-type]
    assert list(plot.dimension_values(2)) == list(mdata.obs["condition"])


def test_pl_embedding_v2_joint_basis_and_no_colour(hv: ModuleType, scanpy_v2: None, mdata: MuData) -> None:
    import muon as mu

    plot = mu.pl.embedding(mdata, basis="X_joint")
    assert isinstance(plot, hv.Scatter)
    assert len(plot) == mdata.n_obs


def test_pl_embedding_v2_feature_colour(hv: ModuleType, scanpy_v2: None, mdata: MuData) -> None:
    import muon as mu

    plot = mu.pl.embedding(mdata, basis="mod1:umap", color="mod1_g0")
    assert isinstance(plot, hv.Scatter)
    np.testing.assert_allclose(plot.dimension_values(2), mdata.mod["mod1"][:, "mod1_g0"].X.ravel())  # type:ignore[union-attr]


def test_pl_embedding_v2_several_colours(hv: ModuleType, scanpy_v2: None, mdata: MuData) -> None:
    import muon as mu

    layout = mu.pl.embedding(mdata, basis="mod1:umap", color=["condition", "mod2_g0"])
    assert isinstance(layout, hv.Layout)
    assert len(layout) == 2


def test_pl_umap_v2(hv: ModuleType, scanpy_v2: None, mdata: MuData) -> None:
    import muon as mu

    plot = mu.pl.umap(mdata, color="score")
    assert isinstance(plot, hv.Scatter)
    assert len(plot) == mdata.n_obs


def test_pl_scatter_v2(hv: ModuleType, scanpy_v2: None, mdata: MuData) -> None:
    import muon as mu

    A = mu.pl.hv_init()
    kdims = [A.mod["mod1"].X[:, "mod1_g0"], A.mod["mod2"].X[:, "mod2_g0"]]
    plot = mu.pl.scatter(mdata, kdims, color=A.obs["condition"])
    assert isinstance(plot, hv.Scatter)
    np.testing.assert_allclose(plot.dimension_values(0), mdata.mod["mod1"][:, "mod1_g0"].X.ravel())  # type:ignore[union-attr]
    np.testing.assert_allclose(plot.dimension_values(1), mdata.mod["mod2"][:, "mod2_g0"].X.ravel())  # type:ignore[union-attr]


def test_pl_scatter_v2_has_scanpys_signature(scanpy_v2: None) -> None:
    import inspect

    import muon as mu

    params = inspect.signature(mu.pl.scatter).parameters
    assert [(p.name, p.kind.name) for p in params.values()] == [
        ("data", "POSITIONAL_ONLY"),
        ("kdims", "POSITIONAL_OR_KEYWORD"),
        ("vdims", "POSITIONAL_OR_KEYWORD"),
        ("color", "KEYWORD_ONLY"),
    ]


def test_pl_scatter_v2_several_colours_and_vdims(hv: ModuleType, scanpy_v2: None, mdata: MuData) -> None:
    import muon as mu

    A = mu.pl.hv_init()
    kdims = [A.obsm["X_joint"][:, 0], A.obsm["X_joint"][:, 1]]
    plot = mu.pl.scatter(mdata, kdims, [A.obs["score"]], color=[A.obs["condition"], A.obs["score"]])
    assert isinstance(plot, hv.Layout)
    assert len(plot) == 2


def test_pl_hv_init_v2_returns_a_mudata_accessor(hv: ModuleType, scanpy_v2: None) -> None:
    from hv_anndata import AdDim
    from mudata.acc import MuAcc

    import muon as mu

    A = mu.pl.hv_init()
    assert isinstance(A, MuAcc)
    assert isinstance(A.obs["condition"], AdDim)
    assert isinstance(A.mod["mod1"].X[:, "mod1_g0"], AdDim)


def test_pl_scatter_default_preset_is_the_legacy_function() -> None:
    import inspect

    import muon as mu

    params = inspect.signature(mu.pl.scatter).parameters
    assert list(params)[:4] == ["data", "x", "y", "color"]


def test_pl_hv_init_needs_the_v2_preset() -> None:
    import muon as mu

    with pytest.raises(AttributeError, match="ScanpyV2Preview"):
        mu.pl.hv_init  # noqa: B018


def test_pl_unknown_attribute() -> None:
    import muon as mu

    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        mu.pl.nope  # noqa: B018


def test_pl_v2_options_are_holoviews_options(hv: ModuleType, scanpy_v2: None, mdata: MuData) -> None:
    import muon as mu

    plot = mu.pl.embedding(mdata, basis="mod1:umap", color="condition", size=7)
    assert hv.Store.lookup_options("bokeh", plot, "style").kwargs["size"] == 7


@pytest.fixture
def adata(mdata: MuData) -> AnnData:
    """A plain AnnData with a categorical .obs column, a layer and a .var column of gene symbols."""
    ad = cast(AnnData, mdata.mod["mod1"]).copy()
    ad.obs["condition"] = pd.Categorical(mdata.obs["condition"].to_numpy())
    ad.layers["counts"] = np.asarray(ad.X) * 10
    ad.var["symbol"] = [f"SYM{j}" for j in range(ad.n_vars)]
    return ad


def _column(ad: AnnData, j: int, layer: str | None = None) -> np.ndarray:
    """Variable ``j`` of ``.X``, or of a layer, as a plain array."""
    return np.asarray(ad.X if layer is None else ad.layers[layer])[:, j]


def test_pl_scatter_v2_anndata_variables(hv: ModuleType, scanpy_v2: None, adata: AnnData) -> None:
    import muon as mu

    A = sc.pl.hv_init(None)  # AnnData has its own accessor; `mu.pl.hv_init()` is for MuData
    plot = mu.pl.scatter(adata, [A.X[:, "mod1_g0"], A.X[:, "mod1_g1"]], color=A.obs["condition"])
    assert isinstance(plot, hv.Scatter)
    np.testing.assert_allclose(plot.dimension_values(0), _column(adata, 0))
    np.testing.assert_allclose(plot.dimension_values(1), _column(adata, 1))
    assert list(plot.dimension_values(2)) == list(adata.obs["condition"])


def test_pl_scatter_v2_anndata_layers(hv: ModuleType, scanpy_v2: None, adata: AnnData) -> None:
    import muon as mu

    A = sc.pl.hv_init(None)
    kdims = [A.layers["counts"][:, "mod1_g0"], A.layers["counts"][:, "mod1_g1"]]
    plot = mu.pl.scatter(adata, kdims, color=A.layers["counts"][:, "mod1_g2"])
    assert isinstance(plot, hv.Scatter)
    for dim, j in enumerate((0, 1, 2)):
        np.testing.assert_allclose(plot.dimension_values(dim), _column(adata, j, "counts"))


def test_pl_embedding_v2_anndata_variable_colour(hv: ModuleType, scanpy_v2: None, adata: AnnData) -> None:
    import muon as mu

    plot = mu.pl.embedding(adata, basis="umap", color="mod1_g0")
    assert isinstance(plot, hv.Scatter)
    np.testing.assert_allclose(plot.dimension_values(2), _column(adata, 0))
    plot = mu.pl.embedding(adata, basis="umap", color="SYM0", layer="counts", gene_symbols="symbol")
    assert isinstance(plot, hv.Scatter)
    np.testing.assert_allclose(plot.dimension_values(2), _column(adata, 0, "counts"))


def test_pl_v2_anndata_ambiguous_name(hv: ModuleType, scanpy_v2: None, adata: AnnData) -> None:
    import muon as mu

    adata.obs["mod1_g0"] = 1.0
    with pytest.raises(ValueError, match="both an .obs column and a variable"):
        mu.pl.embedding(adata, basis="umap", color="mod1_g0")


def test_pl_v2_anndata_unknown_name_and_layer(hv: ModuleType, scanpy_v2: None, adata: AnnData) -> None:
    import muon as mu

    with pytest.raises(KeyError, match="neither an .obs column"):
        mu.pl.embedding(adata, basis="umap", color="not_a_name")
    with pytest.raises(KeyError, match="Layer 'nope'"):
        mu.pl.embedding(adata, basis="umap", color="mod1_g0", layer="nope")


def test_pl_v2_anndata_rejects_use_raw(hv: ModuleType, scanpy_v2: None, adata: AnnData) -> None:
    import muon as mu

    with pytest.raises(NotImplementedError, match="use_raw"):
        mu.pl.embedding(adata, basis="umap", use_raw=True)


def test_pl_v2_has_a_hover_tool_by_default(hv: ModuleType, scanpy_v2: None, mdata: MuData) -> None:
    from bokeh.models import HoverTool

    import muon as mu

    plot = mu.pl.embedding(mdata, basis="mod1:umap", color="condition")
    assert any(isinstance(t, HoverTool) for t in hv.render(plot, backend="bokeh").tools)


def test_pl_v2_tools_can_be_overridden(hv: ModuleType, scanpy_v2: None, mdata: MuData) -> None:
    from bokeh.models import HoverTool

    import muon as mu

    plot = mu.pl.embedding(mdata, basis="mod1:umap", color="condition", tools=["pan"])
    assert not any(isinstance(t, HoverTool) for t in hv.render(plot, backend="bokeh").tools)


def test_pl_scatter_v2_misaligned_modality(hv: ModuleType, scanpy_v2: None) -> None:
    """Cells that a modality lacks are gaps, and the others sit at their global position."""
    import muon as mu

    a = AnnData(np.arange(12, dtype="float32").reshape(6, 2))
    a.obs_names = list("abcdef")
    a.var_names = ["g0", "g1"]
    b = AnnData(100 + np.arange(8, dtype="float32").reshape(4, 2))  # lacks cells b and e, and is reordered
    b.obs_names = list("fcad")
    b.var_names = ["h0", "h1"]
    mdata = MuData({"a": a, "b": b})
    assert list(mdata.obs_names) == list("abcdef")

    A = mu.pl.hv_init()
    plot = mu.pl.scatter(mdata, [A.mod["a"].X[:, "g0"], A.mod["b"].X[:, "h0"]])
    x = np.ma.masked_invalid(plot.dimension_values(0))  # a gap is a mask or a NaN
    y = np.ma.masked_invalid(plot.dimension_values(1))
    np.testing.assert_array_equal(np.ma.getmaskarray(x), False)
    np.testing.assert_array_equal(np.ma.getmaskarray(y), [False, True, False, False, True, False])
    # b holds the cells f, c, a, d, with the values 100, 102, 104, 106 in its first column
    np.testing.assert_allclose(y.compressed(), [104, 102, 106, 100])
