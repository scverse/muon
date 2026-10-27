import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import reduce
from importlib.metadata import version
from typing import Literal, cast

import numpy as np
from anndata import AnnData
from numba import njit, prange
from packaging.version import Version
from pynndescent.distances import euclidean
from pynndescent.sparse import sparse_euclidean, sparse_jaccard
from scanpy import logging
from scanpy.tools._utils import _choose_representation
from scipy.sparse import (
    SparseEfficiencyWarning,
    csr_array,
    csr_matrix,
    issparse,
    isspmatrix_coo,
    isspmatrix_csc,
    isspmatrix_csr,
    linalg,
    sparray,
    spmatrix,
)
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.utils import check_random_state
from umap.umap_ import nearest_neighbors

if Version(version("scanpy")) < Version("1.10"):
    from scanpy.neighbors import _compute_connectivities_umap as __compute_connectivities_umap

    _compute_connectivities_umap = lambda *args, **kwargs: __compute_connectivities_umap(*args, **kwargs)[1]
else:
    from scanpy.neighbors._connectivity import (  # type:ignore[no-redef]
        umap as _compute_connectivities_umap,
    )

from mudata import MuData

# Computational methods for preprocessing

_euclidean = njit(getattr(euclidean, "py_func", euclidean), inline="always", fastmath=True)
_sparse_euclidean = njit(getattr(sparse_euclidean, "py_func", sparse_euclidean), inline="always")
_sparse_jaccard = njit(getattr(sparse_jaccard, "py_func", sparse_jaccard), inline="always")


@njit
def _jaccard_euclidean_metric(
    x: np.ndarray,
    y: np.ndarray,
    X: np.ndarray,
    neighbors_indices: np.ndarray,
    neighbors_indptr: np.ndarray,
    neighbors_data: np.ndarray,
    N: int,
    bbox_norm: float,
):
    # pynndescent passes the observation indices as 1-element float32 arrays
    i = int(x[0])
    j = int(y[0])
    if i == j:
        return N + 1.0

    from_inds = neighbors_indices[neighbors_indptr[i] : neighbors_indptr[i + 1]]
    from_data = neighbors_data[neighbors_indptr[i] : neighbors_indptr[i + 1]]
    to_inds = neighbors_indices[neighbors_indptr[j] : neighbors_indptr[j + 1]]
    to_data = neighbors_data[neighbors_indptr[j] : neighbors_indptr[j + 1]]
    jac = _sparse_jaccard(from_inds, from_data, to_inds, to_data)

    if jac < 1.0:
        return (N - jac * N) + (bbox_norm - _euclidean(X[i, :], X[j, :])) / bbox_norm
    else:
        return N + 1.0


@njit
def _jaccard_sparse_euclidean_metric(
    x: np.ndarray,
    y: np.ndarray,
    X_indices: np.ndarray,
    X_indptr: np.ndarray,
    X_data: np.ndarray,
    neighbors_indices: np.ndarray,
    neighbors_indptr: np.ndarray,
    neighbors_data: np.ndarray,
    N: int,
    bbox_norm: float,
):
    # pynndescent passes the observation indices as 1-element float32 arrays
    i = int(x[0])
    j = int(y[0])
    if i == j:
        return N + 1.0

    from_inds = neighbors_indices[neighbors_indptr[i] : neighbors_indptr[i + 1]]
    from_data = neighbors_data[neighbors_indptr[i] : neighbors_indptr[i + 1]]
    to_inds = neighbors_indices[neighbors_indptr[j] : neighbors_indptr[j + 1]]
    to_data = neighbors_data[neighbors_indptr[j] : neighbors_indptr[j + 1]]
    jac = _sparse_jaccard(from_inds, from_data, to_inds, to_data)

    if jac < 1.0:
        from_inds = X_indices[X_indptr[i] : X_indptr[i + 1]]
        from_data = X_data[X_indptr[i] : X_indptr[i + 1]]
        to_inds = X_indices[X_indptr[j] : X_indptr[j + 1]]
        to_data = X_data[X_indptr[j] : X_indptr[j + 1]]
        euclidean = _sparse_euclidean(from_inds, from_data, to_inds, to_data)
        return (N - jac * N) + (bbox_norm - euclidean) / bbox_norm
    else:
        return N + 1.0


@njit(parallel=True)
def _sparse_csr_fast_knn_(N: int, indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, n_neighbors: int):
    knn_indptr = np.arange(N * n_neighbors, step=n_neighbors, dtype=indptr.dtype)
    knn_indices = np.zeros((N * n_neighbors,), dtype=indices.dtype)
    knn_data = np.full((N * n_neighbors,), np.nan, dtype=data.dtype)

    # mypy does not consider numba's prange iterable
    for i in prange(indptr.size - 1):  # type:ignore[attr-defined]
        start = indptr[i]
        end = indptr[i + 1]
        cols = indices[start:end]
        rowdata = data[start:end]

        # would like to use argpartition, but not supported by numba
        idx = np.argsort(rowdata)
        startidx = i * n_neighbors
        endidx = (i + 1) * n_neighbors

        real_n_neighbors = end - start
        if real_n_neighbors >= n_neighbors:
            knn_indices[startidx:endidx] = cols[idx[:n_neighbors]]
            knn_data[startidx:endidx] = rowdata[idx[:n_neighbors]]
        else:
            real_endidx = startidx + real_n_neighbors
            knn_indices[startidx:real_endidx] = cols[idx[: real_n_neighbors + 1]]
            knn_indices[real_endidx:endidx] = np.arange(real_n_neighbors, n_neighbors)
            knn_data[startidx:real_endidx] = rowdata[idx[: real_n_neighbors + 1]]

    return knn_data, knn_indices, knn_indptr


# numba doesn't know about SciPy
def _sparse_csr_fast_knn(X: csr_matrix | csr_array, n_neighbors: int):
    data, indices, indptr = _sparse_csr_fast_knn_(X.shape[0], X.indptr, X.indices, X.data, n_neighbors)

    indptr = np.concatenate((indptr, (indices.size,)))
    arr = csr_array((data, indices, indptr), X.shape)
    if np.any(np.diff(X.indptr) < n_neighbors):
        arr.eliminate_zeros()
    return arr


@njit(parallel=True)
def _sparse_csr_ptp_(N: int, indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, typemin: float, typemax: float):
    n_rows = indptr.size - 1

    minelems = np.full((N,), typemax, dtype=data.dtype)
    maxelems = np.full((N,), typemin, dtype=data.dtype)
    zerocols = np.zeros((N,), dtype=indices.dtype)

    for row in range(n_rows):
        cols = indices[indptr[row] : indptr[row + 1]]
        minelems[cols] = np.minimum(minelems[cols], data[indptr[row] : indptr[row + 1]])
        maxelems[cols] = np.maximum(maxelems[cols], data[indptr[row] : indptr[row + 1]])
        zerocols[cols] += 1

    mask = zerocols < n_rows
    maxelems[mask] = np.maximum(maxelems[mask], 0)
    minelems[mask] = np.minimum(minelems[mask], 0)
    return maxelems - minelems


def _sparse_csr_ptp(X: csr_matrix | csr_array):
    if not X.has_canonical_format:
        X.sum_duplicates()
    info = np.finfo(X.dtype) if np.issubdtype(X.dtype, np.floating) else np.iinfo(X.dtype)
    return _sparse_csr_ptp_(X.shape[1], X.indptr, X.indices, X.data, info.min, info.max)


def _make_slice_intervals(idx, maxsize=10000):
    bins = np.concatenate(((-1,), np.where(np.diff(idx) > 1)[0], (idx.size - 1,)))
    allstarts, allstops = [], []
    for start, stop in zip(bins[:-1] + 1, bins[1:], strict=True):
        size = stop - start
        if size > maxsize:
            nbins = size // maxsize
            starts = np.arange(nbins) * maxsize + start
            stops = np.concatenate((starts[1:], (size,)))
            allstarts.append(starts)
            allstops.append(stops)
        else:
            allstarts.append((start,))
            allstops.append((stop,))
    return np.concatenate(allstarts), np.concatenate(allstops)


def _l2norm(adata: AnnData, rep: Iterable[str] | str | None = None, n_pcs: int | None = None):
    X = _choose_representation(adata=adata, use_rep=rep, n_pcs=n_pcs)
    sparse_X = issparse(X)
    if sparse_X:
        X_norm = linalg.norm(X, ord=2, axis=1)
        norm = X / np.expand_dims(X_norm, axis=1)
        if not issparse(norm):
            norm = csr_array(norm)
        norm.data[~np.isfinite(norm.data)] = 0
    else:
        norm = X / np.linalg.norm(X, ord=2, axis=1, keepdims=True)
        norm[~np.isfinite(norm)] = 0
    X.astype(norm.dtype, copy=False)
    if sparse_X and (isspmatrix_csc(X) or isspmatrix_csr(X) or isspmatrix_coo(X)):
        X.data[:] = norm.data[:]
    else:
        X[:] = norm


def l2norm(
    mdata: MuData | AnnData,
    mod: Iterable[str] | str | None = None,
    rep: Iterable[str] | str | None = None,
    n_pcs: Iterable[int] | int | None = None,
    copy: bool = False,
) -> MuData | AnnData | None:
    """Normalize observations to unit L2 norm.

    Args:
        mdata: The MuData or AnnData object to normalize.
        mod: If ``mdata`` is a MuData object, this specifies the modalities to normalize.
            ``None`` indicates all modalities.
        rep: The representation to normalize. ``X`` or any key for ``.obsm`` is valid. If
            ``None``, the representation is chosen automatically. If ``mdata`` is a MuData
            object and this is not an iterable, the given representation will be used for
            all modalities.
        n_pcs: The number of principal components to use. This affects the result only if
            a PCA representation is being normalized. If ``mdata`` is a MuData object and
            this is not an iterable, the given number will be used for all modalities.
        copy: Return a copy instead of writing to `mdata`.

    Returns:
        Depending on ``copy``, returns or updates ``mdata``.
    """
    if isinstance(mdata, AnnData):
        if rep is not None and not isinstance(rep, str):
            it: Iterator[str] = iter(rep)
            rep = next(it)
            try:
                next(it)
            except StopIteration:
                pass
            else:
                raise RuntimeError("If 'rep' is an Iterable, it must have length 1")
        if n_pcs is not None and isinstance(n_pcs, Iterable):
            pit: Iterator[int] = iter(n_pcs)
            n_pcs = next(pit)
            try:
                next(pit)
            except StopIteration:
                pass
            else:
                raise RuntimeError("If 'n_pcs' is an Iterable, it must have length 1")
        if copy:
            mdata = mdata.copy()
        _l2norm(mdata, rep, n_pcs)
    else:
        if mod is None:
            mods = list(mdata.mod.keys())
        elif isinstance(mod, str):
            mods = [mod]
        else:
            mods = list(mod)
        reps = [rep] * len(mods) if rep is None or isinstance(rep, str) else list(rep)
        pcs = [n_pcs] * len(mods) if n_pcs is None or isinstance(n_pcs, int) else list(n_pcs)
        if copy:
            mdata = mdata.copy()
        for m, r, n in zip(mods, reps, pcs, strict=True):
            _l2norm(cast(AnnData, mdata.mod[m]), r, n)

    return mdata if copy else None


def neighbors(
    mdata: MuData,
    n_neighbors: int | None = None,
    n_bandwidth_neighbors: int = 20,
    n_multineighbors: int = 200,
    neighbor_keys: Mapping[str, str | None] | None = None,
    metric: Literal[
        "euclidean",
        "braycurtis",
        "canberra",
        "chebyshev",
        "cityblock",
        "correlation",
        "cosine",
        "dice",
        "hamming",
        "jaccard",
        "jensenshannon",
        "kulsinski",
        "mahalanobis",
        "matching",
        "minkowski",
        "rogerstanimoto",
        "russellrao",
        "seuclidean",
        "sokalmichener",
        "sokalsneath",
        "sqeuclidean",
        "wminkowski",
        "yule",
    ] = "euclidean",
    low_memory: bool | None = None,
    key_added: str | None = None,
    weight_key: str | None = "mod_weight",
    add_weights_to_modalities: bool = False,
    eps: float = 1e-4,
    copy: bool = False,
    random_state: int | np.random.RandomState | None = 42,
) -> MuData | None:
    """Multimodal nearest neighbor search.

    This implements the multimodal nearest neighbor method of :cite:t:`pmid34062119` and :cite:t:`pmid33835024`. The neighbor search
    efficiency on this heavily relies on UMAP. In particular, you may want to decrease n_multineighbors for large
    data set to avoid excessive peak memory use. Note that to achieve results as close as possible to the Seurat
    implementation, observations must be normalized to unit L2 norm (see :func:`l2norm`) prior to running per-modality
    nearest-neighbor search.

    Args:
        mdata: MuData object. Per-modality nearest neighbor search must have already been performed for all modalities
            that are to be used for multimodal nearest neighbor search.
        n_neighbors: Number of nearest neighbors to find. If ``None``, will be set to the arithmetic mean of per-modality
            neighbors.
        n_bandwidth_neighbors: Number of nearest neighbors to use for bandwidth selection.
        n_multineighbors: Number of nearest neighbors in each modality to consider as candidates for multimodal nearest
            neighbors. Only points in the union of per-modality nearest neighbors are candidates for multimodal nearest
            neighbors. This will use the same metric that was used for the nearest neighbor search in the respective modality.
        neighbor_keys: Keys in .uns where per-modality neighborhood information is stored. Defaults to ``"neighbors"``.
            If set, only the modalities present in ``neighbor_keys`` will be used for multimodal nearest neighbor search.
        metric: Distance measure to use. This will only be used in the final step to search for nearest neighbors in the set
            of candidates.
        low_memory: Whether to use the low-memory implementation of nearest-neighbor descent. If not set, will default to True
            if the data set has more than 50 000 samples.
        key_added: If not specified, the multimodal neighbors data is stored in ``.uns["neighbors"]``, distances and
            connectivities are stored in ``.obsp["distances"]`` and ``.obsp["connectivities"]``, respectively. If specified, the
            neighbors data is added to ``.uns[key_added]``, distances are stored in ``.obsp[key_added + "_distances"]`` and
            connectivities in ``.obsp[key_added + "_connectivities"]``.
        weight_key: Weight key to add to each modality's ``.obs`` or to ``mdata.obs``. By default, it is ``"mod_weight"``.
        add_weights_to_modalities: If to add weights to individual modalities. By default, it is ``False``
            and the weights will be added to ``mdata.obs``.
        eps: Small number to avoid numerical errors.
        copy: Return a copy instead of writing to ``mdata``.
        random_state: Random seed.

    Returns:
        Depending on ``copy``, returns or updates ``mdata``. Cell-modality weights will be stored in
        ``.obs["modality_weight"]`` separately for each modality.
    """
    randomstate = check_random_state(random_state)
    mdata = mdata.copy() if copy else mdata
    if neighbor_keys is None:
        modalities = mdata.mod.keys()
        neighbor_keys = {}
    else:
        modalities = neighbor_keys.keys()
    neighbors_params = {}
    reps = {}

    if low_memory or low_memory is None and mdata.n_obs > 50000:
        sparse_matrix_assign_splits = 10000
    else:
        sparse_matrix_assign_splits = 30000

    mod_neighbors = np.empty((len(modalities),), dtype=np.uint16)
    mod_reps = {}
    mod_n_pcs = {}
    for i, mod in enumerate(modalities):
        nkey = neighbor_keys.get(mod, "neighbors")
        try:
            nparams = mdata.mod[mod].uns[nkey]
        except KeyError:
            raise ValueError(
                f'Did not find .uns["{nkey}"] for modality "{mod}". Run `sc.pp.neighbors` on all modalities first.'
            ) from None

        if mdata.mod[mod].n_obs != mdata.n_obs:
            warnings.warn(
                f"Modality {mod} has missing observations. Multimodal nearest neighbor search will "
                "still complete, but the results may be worse than expected.",
                RuntimeWarning,
                stacklevel=1,
            )

        use_rep = nparams["params"].get("use_rep", None)
        n_pcs = nparams["params"].get("n_pcs", None)
        mod_neighbors[i] = nparams["params"].get("n_neighbors", 0)

        neighbors_params[mod] = nparams
        reps[mod] = _choose_representation(adata=mdata.mod[mod], use_rep=use_rep, n_pcs=n_pcs)
        mod_reps[mod] = use_rep if use_rep is not None else -1  # otherwise this is not saved to h5mu
        mod_n_pcs[mod] = n_pcs if n_pcs is not None else -1

    if n_neighbors is None:
        mod_neighbors = mod_neighbors[mod_neighbors > 0]
        n_neighbors = int(round(np.mean(mod_neighbors), 0))

    ratios = np.full((mdata.n_obs, len(modalities)), -np.inf, dtype=np.float64)
    sigmas = {}

    nndistances = {}
    for i1, mod1 in enumerate(modalities):
        nparams1 = neighbors_params[mod1]
        X = reps[mod1]
        neighbordistances = cast(spmatrix | sparray, mdata.mod[mod1].obsp[nparams1["distances_key"]])
        nndistances[mod1] = cnndistances = np.empty((neighbordistances.shape[0],), neighbordistances.dtype)
        # neighborsdistances is a sparse matrix, we can either convert to dense, or loop
        for i in range(neighbordistances.shape[0]):
            nndist = neighbordistances[i, :].data
            if nndist.size == 0:
                raise ValueError(
                    f"Cell {i} in modality {mod1} does not have any neighbors. "
                    "This could be due to subsetting after nearest neighbors calculation. "
                    "Make sure to subset before calculating nearest neighbors."
                )
            cnndistances[i] = nndist.min()

        # We want to get the k-nn with the largest Jaccard distance, but break ties using
        # Euclidean distance. Largest Jaccard distance corresponds to lowest Jaccard index,
        # i.e. 1 - Jaccard distance. The naive version would be to compute pairwise Jaccard and
        # Euclidean distances for all points, but this is low and needs lots of memory. We
        # want to use an efficient k-nn algorithm, however no package that I know of supports
        # tie-breaking k-nn, so we use a custom distance. Jaccard index is always between 0 and 1
        # and has discrete increments of at least 1/N, where N is the number of data points.
        # If we scale the Jaccard indices by N, the minimum Jaccard index will be 1. If we scale
        # all Euclidean distances to be less than one, we can define a combined distance as the
        # sum of the scaled Jaccard index and one minus the Euclidean distances. This is not a
        # proper metric, but UMAP's nearest neighbor search uses NN-descent, which works with
        # arbitrary similarity measures.
        # The scaling factor for the Euclidean distance is given by the length of the diagonal
        # of the bounding box of the data. This can be computed in linear time by just taking
        # the minimal and maximal coordinates of each dimension.
        N = X.shape[0]
        lmemory = low_memory if low_memory is not None else N > 50000
        if issparse(X):
            X = X.tocsr()
            bbox_norm = np.linalg.norm(_sparse_csr_ptp(X), ord=2)
            cmetric: Callable = _jaccard_sparse_euclidean_metric
            metric_kwds = {
                "X_indices": X.indices,
                "X_indptr": X.indptr,
                "X_data": X.data,
                "neighbors_indices": neighbordistances.indices,
                "neighbors_indptr": neighbordistances.indptr,
                "neighbors_data": neighbordistances.data,
                "N": N,
                "bbox_norm": bbox_norm,
            }
        else:
            bbox_norm = np.linalg.norm(np.ptp(X, axis=0), ord=2)
            cmetric = _jaccard_euclidean_metric
            metric_kwds = {
                "X": X,
                "neighbors_indices": neighbordistances.indices,
                "neighbors_indptr": neighbordistances.indptr,
                "neighbors_data": neighbordistances.data,
                "N": N,
                "bbox_norm": bbox_norm,
            }

        logging.info(f"Calculating kernel bandwidth for '{mod1}' modality...")
        nn_indices, _, _ = nearest_neighbors(
            np.arange(N)[:, np.newaxis],
            n_neighbors=n_bandwidth_neighbors,
            metric=cmetric,
            metric_kwds=metric_kwds,
            random_state=randomstate,
            angular=False,
            low_memory=lmemory,
        )

        csigmas = np.empty((N,), dtype=neighbordistances.dtype)
        if issparse(X):
            for i, neighbors in enumerate(nn_indices):
                csigmas[i] = cdist(X[i : (i + 1), :].toarray(), X[neighbors, :].toarray(), metric="euclidean").mean()
        else:
            for i, neighbors in enumerate(nn_indices):
                csigmas[i] = cdist(X[i : (i + 1), :], X[neighbors, :], metric="euclidean").mean()

        currtheta = 0
        thetas = np.full((N, len(modalities) - 1), -np.inf, dtype=neighbordistances.dtype)

        lasti = 0

        logging.info(f"Calculating cell affinities for '{mod1} modality...")
        mod1_map = mdata.obsmap[mod1]
        mod1_map_mask = mod1_map > 0
        for i2, mod2 in enumerate(modalities):
            nparams2 = neighbors_params[mod2]
            neighbordistances = cast(spmatrix | sparray, mdata.mod[mod2].obsp[nparams2["distances_key"]])
            mod2_map = mdata.obsmap[mod2]
            mod2_map_mask = mod2_map > 0
            mod2_revmap = np.argsort(mod2_map)[sum(~mod2_map_mask) :]
            Xidx = np.where(mod1_map_mask & mod2_map_mask)[0]
            r = np.empty(shape=(len(Xidx), X.shape[1]), dtype=neighbordistances.dtype)
            # alternative to the loop would be broadcasting, but this requires converting the sparse
            # connectivity matrix to a dense ndarray and producing a temporary 3d array of size
            # n_cells x n_cells x n_genes => requires a lot of memory
            for i, obs2 in enumerate(mod2_map[Xidx] - 1):
                mod2_neighbors = neighbordistances[obs2, :].nonzero()[1]
                mod1_neighbors = mod1_map[mod2_revmap[mod2_neighbors]]
                mod1_neighbors = mod1_neighbors[mod1_neighbors > 0]
                r[i, :] = np.asarray(np.mean(X[mod1_neighbors - 1, :], axis=0)).squeeze()

            mod1_Xidx = mod1_map[Xidx] - 1
            theta = np.exp(
                -np.maximum(np.linalg.norm(X[mod1_Xidx, :] - r, ord=2, axis=-1) - cnndistances[mod1_Xidx], 0)
                / (csigmas[mod1_Xidx] - cnndistances[mod1_Xidx])
            )
            if i1 == i2:
                currtheta = theta
            else:
                thetas[mod2_map_mask[mod1_map_mask], lasti] = theta
                lasti += 1
        ratios[mod1_map_mask, i1] = currtheta / (np.max(thetas, axis=1) + eps)
        sigmas[mod1] = csigmas

    weights = softmax(np.clip(ratios, 0, 200), axis=1)
    neighbordistances = csr_array((mdata.n_obs, mdata.n_obs), dtype=np.float64)
    largeidx = mdata.n_obs**2 > np.iinfo(np.int32).max
    if largeidx:  # work around scipy bug https://github.com/scipy/scipy/issues/13155
        neighbordistances.indptr = neighbordistances.indptr.astype(np.int64)
        neighbordistances.indices = neighbordistances.indices.astype(np.int64)
    for m in modalities:
        cmetric = neighbors_params[m].get("metric", "euclidean")

        modmap = mdata.obsmap[m]
        modmapmask = modmap > 0
        rep = reps[m][modmap[modmapmask] - 1]
        lmemory = low_memory if low_memory is not None else rep.shape[0] > 50000
        logging.info(f"Calculating nearest neighbor candidates for '{m}' modality...")
        logging.debug(f"Using low_memory={lmemory} for '{m}' modality")
        nn_indices, distances, _ = nearest_neighbors(
            rep,
            n_neighbors=n_multineighbors + 1,
            metric=cmetric,
            metric_kwds={},
            random_state=randomstate,
            angular=False,
            low_memory=lmemory,
        )
        graph = csr_array(
            (
                distances[:, 1:].reshape(-1),
                nn_indices[:, 1:].reshape(-1),
                np.arange((nn_indices.shape[0] + 1) * n_multineighbors, step=n_multineighbors),
            ),
            shape=(rep.shape[0], rep.shape[0]),
        )
        with warnings.catch_warnings():
            # CSR is faster here than LIL, no matter what SciPy says
            warnings.simplefilter("ignore", category=SparseEfficiencyWarning)
            if mdata.n_obs == mdata.mod[m].n_obs:
                if neighbordistances.size == 0:
                    neighbordistances = graph
                else:
                    neighbordistances += graph
            # the naive version of neighbordistances[idx[:, np.newaxis], idx[np.newaxis, :]] += graph
            # uses way too much memory
            else:
                if largeidx:
                    graph.indptr = graph.indptr.astype(np.int64)
                    graph.indices = graph.indices.astype(np.int64)
                fullstarts, fullstops = _make_slice_intervals(np.where(modmapmask)[0], sparse_matrix_assign_splits)
                modstops = np.cumsum(fullstops - fullstarts)
                modstarts = np.concat(((0,), modstops[:-1]))

                for fullidxstart1, fullidxstop1, modidxstart1, modidxstop1 in zip(
                    fullstarts, fullstops, modstarts, modstops, strict=True
                ):
                    for fullidxstart2, fullidxstop2, modidxstart2, modidxstop2 in zip(
                        fullstarts, fullstops, modstarts, modstops, strict=True
                    ):
                        neighbordistances[fullidxstart1:fullidxstop1, fullidxstart2:fullidxstop2] += graph[
                            modidxstart1:modidxstop1, modidxstart2:modidxstop2
                        ]

    neighbordistances.data[:] = 0
    logging.info("Calculating multimodal nearest neighbors...")
    for i, m in enumerate(modalities):
        modmap = mdata.obsmap[m]
        modmap_mask = modmap > 0
        modrevmap = np.argsort(modmap)[sum(~modmap_mask) :]
        if weight_key:
            if add_weights_to_modalities:
                mdata.mod[m].obs[weight_key] = weights[modrevmap, i]
            else:
                # mod_weight -> mod:mod_weight
                mdata.obs[":".join([m, weight_key])] = weights[:, i]

        rep = reps[m][modmap[modmap_mask] - 1]
        cnndistances = nndistances[m]
        csigmas = sigmas[m]
        if issparse(rep):

            def neighdist(cell, nz):
                return cdist(rep[cell, :].toarray()[None, ...], rep[nz, :].toarray(), metric=metric)  # noqa: B023

        else:

            def neighdist(cell, nz):
                return cdist(rep[None, cell, :], rep[nz, :], metric=metric)  # noqa: B023

        for cell_local, cell_global in enumerate(np.where(modmap_mask)[0]):
            row = slice(neighbordistances.indptr[cell_global], neighbordistances.indptr[cell_global + 1])
            nz = neighbordistances.indices[row]
            if len(nz) and np.any(cmask := modmap_mask[nz]):
                neighbordistances.data[row][cmask] += (
                    np.exp(
                        -np.maximum(0, neighdist(cell_local, modmap[nz][cmask] - 1) - cnndistances[cell_local])
                        / (csigmas[cell_local] - cnndistances[cell_local])
                    ).squeeze()
                    * weights[cell_global, i]
                )
    neighbordistances.data = np.sqrt(0.5 * (1 - neighbordistances.data))

    neighbordistances = _sparse_csr_fast_knn(neighbordistances, n_neighbors + 1)

    logging.info("Calculating connectivities...")
    connectivities = _compute_connectivities_umap(
        knn_indices=neighbordistances.indices.reshape((neighbordistances.shape[0], n_neighbors + 1)),
        knn_dists=neighbordistances.data.reshape((neighbordistances.shape[0], n_neighbors + 1)),
        n_obs=neighbordistances.shape[0],
        n_neighbors=n_neighbors + 1,
    )

    neighbordistances.data[np.isnan(neighbordistances.data)] = 0
    connectivities.data[np.isnan(connectivities.data)] = 0
    neighbordistances.eliminate_zeros()
    connectivities.eliminate_zeros()

    if key_added is None:
        key_added = "neighbors"
        conns_key = "connectivities"
        dists_key = "distances"
    else:
        conns_key = f"{key_added}_connectivities"
        dists_key = f"{key_added}_distances"
    neighbors_dict = {
        "connectivities_key": conns_key,
        "distances_key": dists_key,
        "params": {
            "n_neighbors": n_neighbors,
            "n_multineighbors": n_multineighbors,
            "metric": metric,
            "eps": eps,
            "random_state": random_state,
            "use_rep": mod_reps,
            "n_pcs": mod_n_pcs,
            "method": "umap",
        },
    }
    mdata.obsp[dists_key] = neighbordistances
    mdata.obsp[conns_key] = connectivities
    mdata.uns[key_added] = neighbors_dict

    mdata.update_obs()

    return mdata if copy else None


# Utility functions: intersecting observations


def intersect_obs(mdata: MuData) -> None:
    """Subset observations (samples or cells) in-place taking observations present only in all modalities.

    Args:
        mdata: MuData object
    """
    if mdata.isbacked:
        warnings.warn(
            "MuData object is backed. It might be required to re-read the object with `backed=False` to make the intersection work.",
            stacklevel=2,
        )

    common_obs = reduce(lambda x, y: x.intersection(y), [m.obs_names for m in mdata.mod.values()])

    for mod in mdata.mod:
        filter_obs(mdata.mod[mod], common_obs)  # type:ignore[arg-type]

    mdata.update_obs()

    return


# Utility functions: filtering observations or variables


def _filter_attr(
    data: AnnData | MuData,
    attr: Literal["obs", "var"],
    key: str | Sequence[str] | Sequence[bool] | np.ndarray[tuple[int], np.dtype[np.str_] | np.dtype[np.bool]],
    func: Callable | None = None,
) -> None:
    """Filter observations or variables in-place.

    Args:
        data: AnnData or MuData object
        attr: Attribute to filter, either ``"obs"`` or ``"var"``
        key: Names or key to filter
        func: Function to apply to the variable used for filtering.
            If the variable is of type boolean and func is an identity function,
            the func argument can be omitted.
    """
    if data.is_view:
        raise ValueError("The provided data is a view. In-place filtering does not operate on views.")
    if data.isbacked:
        if isinstance(data, AnnData):
            warnings.warn(
                "AnnData object is backed. The requested subset of the matrix .X will be read into memory, and the object will not be backed anymore.",
                stacklevel=2,
            )
        else:
            warnings.warn(
                "MuData object is backed. The requested subset of the .X matrices of its modalities will be read into memory, and the object will not be backed anymore.",
                stacklevel=2,
            )

    assert attr in ("obs", "var"), "Attribute has to be either 'obs' or 'var'."

    df = getattr(data, attr)
    names = getattr(data, f"{attr}_names")
    other = "obs" if attr == "var" else "var"
    other_names = getattr(data, f"{other}_names")
    attrm = getattr(data, f"{attr}m")
    attrp = getattr(data, f"{attr}p")

    if isinstance(key, str):
        if key in df.columns:
            if func is None:
                if df[key].dtypes.name == "bool":

                    def func(x):
                        return x

                else:
                    raise ValueError(f"Function has to be provided since {key} is not boolean")
            subset = func(df[key].values)
        elif key in other_names:
            if func is None:
                raise ValueError(f"Function has to be provided since {key} is not a column in .{attr}.")
            X = data.X
            if X is None:
                raise ValueError(f"Cannot filter by {key} since .X is empty.")
            if attr == "obs":
                subset = func(np.asarray(X[:, np.where(other_names == key)[0]]).reshape(-1))
            else:
                subset = func(np.asarray(X[np.where(other_names == key)[0], :]).reshape(-1))
        else:
            raise ValueError(f"Column name from .{attr} or one of the {other}_names was expected but got {key}.")
    else:
        if func is None:
            if (subset := np.asarray(key)).dtype != bool:
                subset = names.isin(key)
        else:
            raise ValueError(f"When providing {attr}_names directly, func has to be None.")

    if isinstance(data, AnnData):
        # Collect elements to subset
        # NOTE: accessing them after subsetting .obs/.var
        # will fail due to _validate_value()
        attrm = dict(attrm)
        attrp = dict(attrp)
        layers = dict(data.layers)

        # Subset .obs/.var
        setattr(data, f"_{attr}", df[subset])

        # Subset .obsm/.varm
        for k, v in attrm.items():
            attrm[k] = v[subset]
        setattr(data, f"{attr}m", attrm)

        # Subset .obsp/.obsp
        for k, v in attrp.items():
            attrp[k] = v[subset][:, subset]
        setattr(data, f"{attr}p", attrp)

        # Subset layers
        for layername, layer in layers.items():
            if attr == "obs":
                layers[layername] = layer[subset, :]  # type:ignore[index]
            else:
                layers[layername] = layer[:, subset]  # type:ignore[index]
        data.layers = layers

        # Subset .X
        if None not in layers and (X := data.X) is not None:
            Xattr = "_X" if hasattr(data, "_X") else "X"
            try:
                if attr == "obs":
                    setattr(data, Xattr, X[subset, :])
                else:
                    setattr(data, Xattr, X[:, subset])
            except TypeError:
                if attr == "obs":
                    setattr(data, Xattr, X[np.where(subset)[0], :])
                else:
                    setattr(data, Xattr, X[:, np.where(subset)[0]])
                # For some h5py versions, indexing arrays must have integer dtypes
                # https://github.com/h5py/h5py/issues/1847

        if data.isbacked:
            data.file.close()
            data.filename = None

        # Subset raw - only when subsetting obs
        if attr == "obs" and data.raw is not None and data.raw.X is not None:
            data.raw._X = data.raw.X[subset, :]

    else:
        attrmap = getattr(data, f"{attr}map")

        # Subset .obs/.var
        setattr(data, f"_{attr}", df[subset])

        # Subset .obsm/.varm
        for k, v in attrm.items():
            attrm[k] = v[subset]
        setattr(data, f"{attr}m", attrm)

        # Subset .obsp/.varp
        for k, v in attrp.items():
            attrp[k] = v[subset][:, subset]
        setattr(data, f"{attr}p", attrp)

        # _filter_attr() for each modality
        for m, mod in data.mod.items():
            map_subset = attrmap[m][subset]
            attridx = map_subset > 0
            orig_attr = getattr(mod, attr).copy()
            mod_names = getattr(mod, f"{attr}_names")
            _filter_attr(mod, attr, mod_names[map_subset[attridx] - 1])
            cast(AnnData, data.mod[m])._remove_unused_categories(orig_attr, getattr(mod, attr), mod.uns)
            maporder = np.argsort(map_subset[attridx])
            nobsmap = np.empty(maporder.size)
            nobsmap[maporder] = np.arange(1, maporder.size + 1)
            map_subset[attridx] = nobsmap
            getattr(data, f"{attr}map")[m] = map_subset

    return


def filter_obs(
    data: AnnData | MuData,
    var: str | Sequence[str] | Sequence[bool] | np.ndarray[tuple[int], np.dtype[np.str_] | np.dtype[np.bool]],
    func: Callable | None = None,
) -> None:
    """Filter observations (samples or cells) in-place using any column in .obs or in .X.

    Args:
        data: AnnData or MuData object
        var: Column name in .obs or in .X to be used for filtering.
            Alternatively, obs_names can be provided directly.
        func: Function to apply to the variable used for filtering.
            If the variable is of type boolean and func is an identity function,
            the func argument can be omitted.
    """
    _filter_attr(data, "obs", var, func)

    return


def filter_var(
    data: AnnData | MuData,
    var: str | Sequence[str] | Sequence[bool] | np.ndarray[tuple[int], np.dtype[np.str_] | np.dtype[np.bool]],
    func: Callable | None = None,
) -> None:
    """Filter variables (features, e.g. genes) in-place using any column in .var or row in .X.

    Args:
        data: AnnData or MuData object
        var: Column name in .var or row name in .X to be used for filtering.
            Alternatively, var_names can be provided directly.
        func: Function to apply to the variable used for filtering.
            If the variable is of type boolean and func is an identity function,
            the func argument can be omitted.
    """
    _filter_attr(data, "var", var, func)

    return


# Subsampling observations


def sample_obs(
    data: AnnData | MuData, frac: float = 0.1, groupby: str | None = None, min_n: int | None = None
) -> AnnData | MuData:
    """Return a view with a subsample of the observations.

    Args:
        data: AnnData or MuData object.
        frac: A fraction of observations to return.
        groupby: Categorical column in ``.obs`` that is used for prior grouping
            before sampling observations.
        min_n: Return ``min_n`` observations if the fraction ``frac`` of observations
            is below ``min_n``. When ``groupby`` is not None, ``min_n`` is applied per group.
    """
    if groupby is None:
        new_n = np.ceil(data.n_obs * frac).astype(int)
        if min_n is not None and new_n < min_n:
            new_n = min_n
        obs_indices = np.random.choice(range(data.n_obs), size=new_n, replace=False)
        return data[obs_indices]
    elif groupby not in data.obs:
        raise ValueError(f"{groupby} is not in .obs")
    elif data.obs[groupby].dtype != "category":
        raise TypeError(f".obs['{groupby}'] is not categorical")
    else:
        obs_names = []
        for cat in data.obs[groupby].cat.categories:
            view = data[data.obs[groupby] == cat]
            new_n = np.ceil(view.n_obs * frac).astype(int)
            if min_n is not None and new_n < min_n:
                new_n = min_n
            obs_names.append(np.random.choice(view.obs_names.values, size=new_n, replace=False))
        return data[np.concatenate(obs_names)]
