from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from anndata import AnnData
from matplotlib.axes import Axes
from mudata import MuData
from scipy.sparse import issparse

from . import _hv
from ._hv import _scanpy_preset_is_v2, reject_v2_options, v2_embedding
from .utils import _get_values

if TYPE_CHECKING:
    import holoviews as hv

#
# Scatter
#
# `scatter` and `hv_init` depend on scanpy's preset, as in `scanpy.pl`: with `ScanpyV2Preview` they have scanpy's new
# signatures and return HoloViews plots, otherwise `scatter` is the matplotlib-based function below (see `__getattr__`).


def _scatter_v1(
    data: AnnData | MuData,
    x: str | None = None,
    y: str | None = None,
    color: str | Sequence[str] | None = None,
    use_raw: bool | Mapping[str, bool] = False,
    layers: str
    | tuple[str, str, str]
    | Mapping[str, str]
    | tuple[Mapping[str, str], Mapping[str, str], Mapping[str, str]]
    | None = None,
    gene_symbols: str | Mapping[str, str | None] | None = None,
    **kwargs,
) -> Axes | list[Axes] | None:
    """Scatter plot along observations or variables axes.

    Variables in each modality can be referenced, e.g. ``"rna:X_pca"``.

    See :func:`scanpy.pl.scatter` for details. With scanpy's ``ScanpyV2Preview`` preset, ``muon.pl.scatter`` is a
    different function with scanpy's new signature ``scatter(data, /, kdims, vdims=(), *, color=None)``, and
    :func:`muon.pl.hv_init` returns the accessor to build ``kdims`` and ``color`` with.

    Args:
        data: MuData or AnnData object
        x: x coordinate
        y: y coordinate
        color: Keys or a single key for variables or annotations of observations (.obs columns),
            or a hex colour specification.
        use_raw: Use `.raw` attribute of the modality where a feature (from `color`) is derived from.
            If a mapping is given, it must have one netry for each modality.
        layers: Names of the layers where x, y, and color come from. No layer is used by default.
            A single layer value will be expanded to [layer, layer, layer]. If a mapping is given, it must
            have one entry for each modality.
        gene_symbols: Column of `.var` to search for `color` in. If a mapping is given, it must have one
            entry for each modality.
        **kwargs: Additional keyword arguments passed to :func:`scanpy.pl.scatter`.
    """
    if isinstance(data, AnnData):
        localvars = locals()
        for arg in ("use_raw", "layers", "gene_symbols"):
            if isinstance(localvars[arg], Mapping):
                raise ValueError(f"`{arg}` can only be a dictionary if `data` is a `MuData` object.")
        return sc.pl.scatter(data, x=x, y=y, color=color, use_raw=use_raw, layers=layers, **kwargs)

    if isinstance(layers, str | Mapping) or layers is None:
        clayers = (layers, layers, layers)
    else:
        clayers = layers

    obs = pd.DataFrame(
        {
            x: _get_values(data, x, use_raw=use_raw, layer=clayers[0], gene_symbols=gene_symbols),
            y: _get_values(data, y, use_raw=use_raw, layer=clayers[1], gene_symbols=gene_symbols),
        }
    )
    obs.index = data.obs_names
    if color is not None:
        # Workaround for scanpy#311, scanpy#1497
        color_obs: pd.DataFrame
        if isinstance(color, str):
            color_obs = pd.DataFrame(
                {color: _get_values(data, color, use_raw=use_raw, layer=clayers[2], gene_symbols=gene_symbols)}
            )
        else:
            color_obs = cast(
                pd.DataFrame, _get_values(data, color, use_raw=use_raw, layer=clayers[2], gene_symbols=gene_symbols)
            )

        color_obs.index = data.obs_names
        obs = pd.concat([obs, color_obs], axis=1, ignore_index=False)

    ad = AnnData(obs=obs, uns=data.uns)

    # Note that use_raw and layers are not provided to the plotting function
    # as the corresponding values were fetched from individual modalities
    # and are now stored in .obs
    retval = sc.pl.scatter(ad, x=x, y=y, color=color, **kwargs)
    if color is not None:
        try:
            data.uns[f"{color}_colors"] = ad.uns[f"{color}_colors"]
        except KeyError:
            pass
    return retval


def __getattr__(name: str) -> Any:
    """Resolve ``scatter`` and ``hv_init`` by scanpy's preset, like ``scanpy.pl`` does."""
    if name == "scatter":
        return _hv.v2_scatter if _scanpy_preset_is_v2() else _scatter_v1
    if name == "hv_init":
        if _scanpy_preset_is_v2():
            return _hv.v2_hv_init
        msg = "`muon.pl.hv_init` needs scanpy's preset: `sc.settings.preset = sc.Preset.ScanpyV2Preview`."
        raise AttributeError(msg)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


#
# Embedding
#


def embedding(
    data: AnnData | MuData,
    basis: str,
    color: str | Sequence[str] | None = None,
    use_raw: bool | Mapping[str, bool] = False,
    layer: str | Mapping[str, str | None] | None = None,
    gene_symbols: str | Mapping[str, str | None] | None = None,
    **kwargs,
) -> Axes | list[Axes] | hv.Scatter | hv.Layout | None:
    """Scatter plot for .obs.

    Produce a scatter plot in the define basis, which can also be a basis inside any modality, e.g. ``"rna:X_pca"``.

    See :func:`scanpy.pl.embedding` for details.

    Args:
        data: MuData or AnnData object
        basis: Name of the `obsm` basis to use
        color: Keys for variables or annotations of observations (.obs columns).
            Can be from any modality.
        use_raw: Use `.raw` attribute of the modality where a feature (from `color`) is derived from.
            If `None`, defaults to `True` if `.raw` is present and a valid `layer` is not provided.
            If a mapping is given, it must have one entry for each modality.
        layer: Name of the layer in the modality where a feature (from `color`) is derived from.
            A mapping from modality names to layer names can be provided in order to use a different
            layer for each modality. No layer is used by default. If a mapping is given, it must have one
            entry for each modality.
        gene_symbols: Column of `.var` to search for `color` in. If a mapping is given, it must have one entry
            for each modality.
        **kwargs: Additional keyword arguments passed to :func:`scanpy.pl.embedding`.
    """
    if isinstance(data, AnnData):
        localvars = locals()
        for arg in ("use_raw", "layer", "gene_symbols"):
            if isinstance(localvars[arg], Mapping):
                raise ValueError(f"`{arg}` can only be a dictionary if `data` is a `MuData` object.")
        if _scanpy_preset_is_v2():
            reject_v2_options(use_raw=use_raw)
            return v2_embedding(
                data,
                basis,
                color,
                layer=cast("str | None", layer),
                gene_symbols=cast("str | None", gene_symbols),
                **kwargs,
            )
        return sc.pl.embedding(
            data, basis=basis, color=color, use_raw=use_raw, layer=layer, gene_symbols=gene_symbols, **kwargs
        )

    # `data` is MuData
    if basis not in data.obsm and "X_" + basis in data.obsm:
        basis = "X_" + basis

    if basis in data.obsm:
        adata: AnnData | MuData = data
        basis_mod = basis
    else:
        # basis is not a joint embedding
        try:
            mod, basis_mod = basis.split(":")
        except ValueError:
            raise ValueError(f"Basis {basis} is not present in the MuData object (.obsm)") from None

        if mod not in data.mod:
            raise ValueError(
                f"Modality {mod} is not present in the MuData object with modalities {', '.join(data.mod)}"
            )

        adata = data.mod[mod]
        if basis_mod not in adata.obsm:
            if "X_" + basis_mod in adata.obsm:
                basis_mod = "X_" + basis_mod
            elif len(adata.obsm) > 0:
                raise ValueError(
                    f"Basis {basis_mod} is not present in the modality {mod} with embeddings {', '.join(adata.obsm)}"
                )
            else:
                raise ValueError(f"Basis {basis_mod} is not present in the modality {mod} with no embeddings")

    obs = data.obs.loc[adata.obs.index.values, :]

    if not isinstance(use_raw, Mapping):
        use_rawd = use_raw
        use_raw = defaultdict(lambda: use_rawd)
    if not isinstance(layer, Mapping):
        layerd = layer
        layer = defaultdict(lambda: layerd)
    if not isinstance(gene_symbols, Mapping):
        gene_symbolsd = gene_symbols
        gene_symbols = defaultdict(lambda: gene_symbolsd)

    if color is None:
        ad = AnnData(obs=obs, obsm=adata.obsm, obsp=adata.obsp)
        if _scanpy_preset_is_v2():
            return v2_embedding(ad, basis_mod, **kwargs)
        return sc.pl.embedding(ad, basis=basis_mod, **kwargs)

    # Some `color` has been provided
    if isinstance(color, str):
        color = [color]
    elif not isinstance(color, Iterable):
        raise TypeError("Expected color to be a string or an iterable.")
    keys = color

    varidx = {}
    for m, mdata in data.mod.items():
        if use_raw[m]:
            if layer[m] is not None:
                raise ValueError("use_raw cannot be True when a layer is specified.")
            if mdata.raw is None:
                raise ValueError(f"use_raw=True but raw is None for modality {m}.")

        var = mdata.var if not use_raw[m] else mdata.raw.var  # type:ignore[union-attr]
        varidx[m] = var.index if gene_symbols[m] is None else pd.Index(var[gene_symbols[m]])

    # Fetch respective features
    if not all(key in obs for key in keys):
        # {'rna': [True, False], 'prot': [False, True]}
        keys_in_mod = {m: [key in varidx[m] for key in keys] for m in data.mod}

        # e.g. color="rna:CD8A" - especially relevant for mdata.axis == -1
        mod_key_modifier: dict[str, str] = {}
        for i, k in enumerate(keys):
            mod_key_modifier[k] = k
            for m in data.mod.keys():
                if not keys_in_mod[m][i]:
                    k_clean = k
                    if k.startswith(f"{m}:"):
                        k_clean = k.split(":", 1)[1]

                    keys_in_mod[m][i] = k_clean in varidx[m]
                    if keys_in_mod[m][i]:
                        mod_key_modifier[k] = k_clean

        for m, mdata in data.mod.items():
            if np.sum(keys_in_mod[m]) > 0:
                mod_keys = [mod_key_modifier[k] for i, k in enumerate(keys) if keys_in_mod[m][i]]
                obs = obs.join(
                    sc.get.obs_df(
                        mdata, keys=mod_keys, layer=layer[m], use_raw=use_raw[m], gene_symbols=gene_symbols[m]
                    ),
                    how="left",
                )

        color = [mod_key_modifier[k] for k in keys]

    ad = AnnData(obs=obs, obsm=adata.obsm, obsp=adata.obsp, uns=adata.uns)
    if _scanpy_preset_is_v2():
        return v2_embedding(ad, basis_mod, color, **kwargs)
    retval = sc.pl.embedding(ad, basis=basis_mod, color=color, **kwargs)
    for key, col in zip(keys, color, strict=True):
        with suppress(KeyError):
            adata.uns[f"{key}_colors"] = ad.uns[f"{col}_colors"]
    return retval


def mofa(mdata: MuData, **kwargs) -> Axes | list[Axes] | hv.Scatter | hv.Layout | None:
    """Scatter plot in MOFA factors coordinates.

    See :func:`muon.pl.embedding` for details.
    """
    return embedding(mdata, basis="mofa", **kwargs)


def umap(mdata: MuData, **kwargs) -> Axes | list[Axes] | hv.Scatter | hv.Layout | None:
    """UMAP Scatter plot.

    See :func:`muon.pl.embedding` for details.
    """
    return embedding(mdata, basis="umap", **kwargs)


#
# Histogram
#


def histogram(
    data: AnnData | MuData,
    keys: str | Sequence[str],
    groupby: str | Sequence[str] | None = None,
    show: bool | None = None,
    save: str | bool | None = None,
    **kwargs,
) -> None:
    """Plot Histogram of Fragment lengths within specified region.

    Args:
        data: AnnData object with peak counts or multimodal MuData object.
        keys: Keys to plot.
        groupby: Column name(s) of .obs slot of the AnnData object according to which the plot is split.
        show: Show the plot, do not return axis.
        save: If `True` or a `str`, save the figure.
            A string is appended to the default filename.
            Infer the filetype if ending on {`'.pdf'`, `'.png'`, `'.svg'`}.
        **kwargs: Additional keyword arguments passed to the seaborn histogram function.
    """
    from scanpy.plotting._utils import savefig_or_show

    if not isinstance(data, AnnData) and not isinstance(data, MuData):
        raise TypeError("Expected AnnData or MuData object with 'atac' modality")

    if isinstance(keys, str):
        keys = [keys]

    obs = cast(pd.DataFrame, data.obs)
    obs_keys = [i for i in keys if i in obs.columns]
    var_keys = [i for i in keys if i in data.var.index.values]
    if len(obs_keys) + len(var_keys) != len(keys):
        raise ValueError("Keys should be columns of .obs or some of .var_names")

    df = obs.loc[:, obs_keys]

    # Fetch respective features
    if len(var_keys) > 0:
        if isinstance(data, MuData):
            # Find the respective modality
            keys_in_mod = {m: [key in data.mod[m].var_names for key in keys] for m in data.mod}
        else:  # AnnData
            adata = data
            keys_in_mod = {"adata": [key in adata.var_names for key in keys]}

        for m, m_bool in keys_in_mod.items():
            if isinstance(data, MuData):
                adata = cast(AnnData, data.mod[m])
            if np.sum(m_bool) > 0:
                # Some keys in this modality
                mod_keys = np.array(keys)[keys_in_mod[m]]

                if adata.raw is not None:
                    x = adata.raw[:, mod_keys].X
                else:
                    x = adata[:, mod_keys].X

                x = x.toarray() if issparse(x) else x  # type:ignore[union-attr]
                x_df = pd.DataFrame(x, index=adata.obs_names, columns=mod_keys)  # type:ignore[arg-type]
                df = pd.concat([df, x_df], axis=1)

    # Handle sns.distplot deprecation and sns.histplot addition
    hist = sns.histplot if hasattr(sns, "histplot") else sns.distplot

    if groupby is None:
        df = df.melt()
        g = sns.FacetGrid(df, col="variable", sharey=False, sharex=False)
        g.map(hist, "value", **kwargs)
        [x.set_xlabel(keys[i]) for i, x in enumerate(g.axes[0])]
        [x.set_title("") for i, x in enumerate(g.axes[0])]

    elif groupby is not None:
        if isinstance(groupby, str):
            groupby = [groupby]

        if len(groupby) > 2:
            raise ValueError("Maximum 2 categories in groupby")
        elif len(groupby) == 2 and len(keys) > 1:
            raise ValueError("Maximum 1 category in groupby with more than 1 key")

        if len(groupby) == 1:
            df = pd.concat((df, obs.loc[:, groupby]), axis=1)
            df = df.melt(id_vars=groupby[0], ignore_index=False)
            g = sns.FacetGrid(df, col=groupby[0], row="variable", sharey=False, sharex=False)
            g.map(hist, "value", **kwargs)
            [x.set_xlabel(keys[row]) for row in range(len(g.axes)) for i, x in enumerate(g.axes[row])]
            [
                x.set_title(f"{groupby[0]} {g.col_names[i]}")
                for row in range(len(g.axes))
                for i, x in enumerate(g.axes[row])
            ]

        else:
            # 1 key, 2 groupby arguments
            g = sns.FacetGrid(df, col=groupby[0], row=groupby[1], sharey=False, sharex=False)
            g.map(hist, keys[0], **kwargs)
            [x.set_xlabel(keys[0]) for row in range(len(g.axes)) for i, x in enumerate(g.axes[row])]
            [
                x.set_title(f"{groupby[0]} {g.row_names[col]} | {groupby[1]} {g.row_names[row]}")
                for row in range(len(g.axes))
                for col, x in enumerate(g.axes[row])
            ]

    savefig_or_show("histogram_", show=show, save=save)


def mofa_loadings(
    mdata: MuData,
    factors: str | Sequence[int] | None = None,
    include_lowest: bool = True,
    n_points: int | None = None,
    show: bool | None = None,
    save: str | bool | None = None,
) -> None:
    """Rank genes according to contributions to MOFA factors.

    Mirrors the interface of scanpy.pl.pca_loadings.

    Args:
        mdata: MuData objects with .obsm["X_mofa"] and .varm["LFs"].
        factors: For example, ``'1,2,3'`` means ``[1, 2, 3]``, first, second, third factors.
        include_lowest: Whether to show the variables with both highest and lowest loadings.
        n_points: Number of variables to plot for each factor.
        show: Show the plot, do not return axis.
        save: If `True` or a `str`, save the figure.
            A string is appended to the default filename.
            Infer the filetype if ending on {`'.pdf'`, `'.png'`, `'.svg'`}.
    """
    from scanpy.plotting._anndata import ranking
    from scanpy.plotting._utils import savefig_or_show

    if factors is None:
        factors = [1, 2, 3]
    elif isinstance(factors, str):
        factors = [int(x) for x in factors.split(",")]
    indices = np.array(factors) - 1

    if np.any(indices < 0):
        raise ValueError("Component indices must be greater than zero.")

    if n_points is None:
        n_points = min(30, mdata.n_vars)
    elif mdata.n_vars < n_points:
        raise ValueError(f"Tried to plot {n_points} variables, but passed mudata only has {mdata.n_vars}.")

    for m in mdata.mod:
        ranking(
            mdata[:, mdata.varmap[m] != 0],
            "varm",
            "LFs",
            n_points=n_points,
            indices=indices,
            include_lowest=include_lowest,
        )

        savefig_or_show("mofa_loadings_", show=show, save=save)
