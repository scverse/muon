"""Plotting under scanpy's ``ScanpyV2Preview`` preset, where scanpy's plotting functions return HoloViews elements.

Muon registers no HoloViews interface itself. ``sc.pl.hv_init`` registers the one from ``hv-anndata``, which reads a
:class:`~mudata.MuData` as well as an :class:`~anndata.AnnData` since version 0.1.3 (``MuData`` understands the same
``anndata.acc`` references, e.g. ``mdata[A.obs["x"]]``). ``scanpy`` and ``holoviews`` are imported lazily, so nothing
here is imported unless the preset is active.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from typing import Literal

    import holoviews as hv
    from anndata import AnnData
    from anndata.acc import AdAcc, AdRef
    from hv_anndata import AdDim
    from mudata import MuData
    from mudata.acc import MuAcc


def _scanpy_preset_is_v2() -> bool:
    """Whether the installed scanpy has presets and the active one is ``ScanpyV2Preview``."""
    import scanpy as sc

    preset_enum = getattr(sc, "Preset", None)  # scanpy versions without presets have no `Preset`
    v2 = getattr(preset_enum, "ScanpyV2Preview", None)
    return v2 is not None and getattr(sc.settings, "preset", None) is v2


def _v2_ref(ad: AnnData, A: AdAcc, key: str, layer: str | None, gene_symbols: str | None) -> AdRef:
    """Turn a name into an ``hv-anndata`` reference: an ``.obs`` column, or a variable read from ``.X`` or a layer.

    As in ``scanpy``, ``gene_symbols`` is the ``.var`` column that variable names are looked up in. A name that is
    both an ``.obs`` column and a variable is ambiguous and raises an error.
    """
    if gene_symbols is None:
        var_names = [key] if key in ad.var_names else []
    elif gene_symbols in ad.var.columns:
        var_names = list(ad.var_names[(ad.var[gene_symbols] == key).to_numpy()])
    else:
        msg = f"`gene_symbols` column {gene_symbols!r} not found in .var."
        raise KeyError(msg)

    if key in ad.obs.columns:
        if var_names:
            msg = f"{key!r} is both an .obs column and a variable name; rename one of them."
            raise ValueError(msg)
        return A.obs[key]
    if not var_names:
        where = "variable name" if gene_symbols is None else f"value of .var[{gene_symbols!r}]"
        msg = f"{key!r} is neither an .obs column nor a {where}."
        raise KeyError(msg)
    if len(var_names) > 1:
        msg = f"{key!r} matches several variables in .var[{gene_symbols!r}]: {', '.join(map(str, var_names))}."
        raise ValueError(msg)

    if layer is None:
        return A.X[:, var_names[0]]
    if layer not in ad.layers:
        msg = f"Layer {layer!r} not found in .layers."
        raise KeyError(msg)
    return A.layers[layer][:, var_names[0]]


def _v2_refs(
    ad: AnnData, A: AdAcc, keys: str | Sequence[str] | None, layer: str | None = None, gene_symbols: str | None = None
) -> AdRef | list[AdRef] | None:
    """Turn names into ``hv-anndata`` references (``None`` stays ``None``; one name gives one reference)."""
    if keys is None:
        return None
    names = [keys] if isinstance(keys, str) else list(keys)
    refs = [_v2_ref(ad, A, k, layer, gene_symbols) for k in names]
    return refs[0] if len(refs) == 1 else refs


def _v2_options(plot: hv.Scatter | hv.Layout, options: dict[str, object]) -> hv.Scatter | hv.Layout:
    """Add a hover tool (Bokeh) and apply extra keyword arguments as options of every scatter plot.

    The options are applied to the plots and not to a surrounding ``Layout``, which HoloViews does not support.
    Keyword arguments override the defaults, e.g. ``tools=["pan"]`` removes the hover tool.
    """
    import holoviews as hv

    if "bokeh" in getattr(hv.Store, "renderers", {}):
        plot = plot.opts(hv.opts.Scatter(tools=["hover"], backend="bokeh"))
    if options:
        plot = plot.opts(hv.opts.Scatter(**options))
    return plot


def v2_hv_init(*backends: Literal["bokeh", "matplotlib", "plotly"] | None) -> MuAcc[AdRef]:
    """Counterpart of ``scanpy.pl.hv_init`` that returns an accessor for a :class:`~mudata.MuData`.

    Registers the ``hv-anndata`` interface and initializes a HoloViews backend, like ``scanpy.pl.hv_init``, but returns
    ``hv_anndata.MA``, a :class:`~mudata.acc.MuAcc` whose references address a ``MuData``, e.g.
    ``A.mod["rna"].X[:, "gene"]`` or ``A.obs["x"]``. Data from a modality is aligned to the global observations, so
    modalities with missing or reordered observations plot correctly. For a plain ``AnnData``, use the ``AdAcc``
    returned by ``scanpy.pl.hv_init``.
    """
    import scanpy as sc

    try:
        from hv_anndata import MA
    except ImportError as e:  # `MA` needs hv-anndata 0.1.5 or newer, and its `mudata` extra
        msg = "`muon.pl.hv_init` needs hv-anndata>=0.1.5 with its mudata extra: pip install 'hv-anndata[mudata]>=0.1.5'"
        raise ImportError(msg) from e

    sc.pl.hv_init(*backends)
    return MA


def v2_scatter(
    data: AnnData | MuData,
    /,
    kdims: Collection[AdDim],
    vdims: Collection[AdDim] = (),
    *,
    color: AdDim | Collection[AdDim] | None = None,
) -> hv.Scatter | hv.Layout:
    """Counterpart of ``scanpy.pl.scatter`` under the ``ScanpyV2Preview`` preset, with the same signature.

    ``kdims`` are the two accessor references to plot, ``vdims`` additional values to carry along (e.g. for the hover
    tool) and ``color`` one or several references to colour by. Get references from :func:`muon.pl.hv_init`, e.g.
    ``A.mod["rna"].X[:, "gene"]`` or ``A.obs["column"]``.
    """
    import scanpy as sc

    sc.pl.hv_init(None)  # registers the interface; does not load a plotting backend
    return _v2_options(sc.pl.scatter(data, kdims, vdims, color=color), {})


def v2_embedding(
    ad: AnnData,
    basis: str,
    color: str | Sequence[str] | None = None,
    layer: str | None = None,
    gene_symbols: str | None = None,
    **kwargs: object,
) -> hv.Scatter | hv.Layout:
    """Counterpart of ``scanpy.pl.embedding(ad, basis=basis, color=color)`` under the ``ScanpyV2Preview`` preset.

    The first two components of ``ad.obsm[basis]`` are plotted. ``color`` are ``.obs`` columns or variable names;
    variables are read from ``layer`` (``.X`` by default) and looked up in the ``.var`` column ``gene_symbols``.
    Extra keyword arguments are HoloViews options, not matplotlib ones.
    """
    import scanpy as sc

    A = sc.pl.hv_init(None)
    if basis not in ad.obsm:
        available = ", ".join(ad.obsm.keys()) or "none"
        msg = f"Basis {basis!r} is not present in .obsm (available: {available})."
        raise KeyError(msg)
    color_refs = _v2_refs(ad, A, color, layer, gene_symbols)
    return _v2_options(sc.pl.scatter(ad, A.obsm[basis][:, [0, 1]], color=color_refs), kwargs)


def reject_v2_options(**options: object) -> None:
    """Raise if a matplotlib/scanpy-v1 only option was set while the ``ScanpyV2Preview`` preset is active."""
    set_options = [k for k, v in options.items() if v not in (None, False)]
    if set_options:
        msg = f"{set_options} are not supported with scanpy's ScanpyV2Preview preset for AnnData input."
        raise NotImplementedError(msg)
