# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [Unreleased]

### Added

- `pl.hv_init` (with the `ScanpyV2Preview` preset) initializes HoloViews like `scanpy.pl.hv_init`, but returns a
  `hv_anndata.MA` to build references for a `MuData`, e.g. `A.mod["rna"].X[:, "gene"]`. Modalities with missing or
  reordered observations are aligned to the global observations. This needs `hv-anndata>=0.1.5` with its `mudata`
  extra. For a plain `AnnData`, use the accessor from `scanpy.pl.hv_init`.

### Changed

- With the `ScanpyV2Preview` preset, `pl.scatter` has scanpy's signature, `scatter(data, /, kdims, vdims=(), *,
  color=None)`, and takes accessor references instead of names. `x`, `y`, `layers`, `gene_symbols`, `use_raw` and extra
  keyword arguments are gone. The signature without the preset is unchanged. `pl.embedding` is not affected.

### Fixed

- `atac.tl.add_genes_peaks_groups` and `atac.tl.rank_peaks_groups` no longer shift gene names, peak types and distances to
  the wrong peaks when some ranked peaks have no annotation, and no longer convert the distances in the peak annotation
  table to strings.

## [0.2.2]

### Added

- With the `ScanpyV2Preview` preset, `pl.scatter`, `pl.embedding`, `pl.umap` and `pl.mofa` return HoloViews plots (a
  `hv.Layout` for several `color` keys) instead of calling scanpy's matplotlib functions, which no longer exist under
  that preset. The plots have a hover tool by default, and extra keyword arguments are HoloViews options. For `AnnData`
  input, `x`, `y` and `color` can be `.obs` columns or variable names (read from `.X` or from `layer(s)`, and looked up
  in `gene_symbols`); a name that is both raises an error, and `use_raw` is not supported. A `MuData` can also be passed
  to scanpy's HoloViews plotting functions; this needs `hv-anndata>=0.1.3` and `mudata>=0.3.10`.

### Fixed

- `prot.pp.clr` now also works if the input has an integer dtype.
- fix handling of misaligned modalities when plotting global embeddings with modality-specific metadata.

## [0.2.1]

### Fixed

- a regression in 0.2.0 where `tl.mofa` centered the input data in place, overwriting it
- a regression in 0.2.0 where `tl.mofa` messed up the ordering of `.varm["LFs"]` if the modalities were not in alphabetical order
- a regression in 0.2.0 where `tl.mofa` didn't handle non-`None` values for the `use_obs` parameter

## [0.2.0]

### Added

- `pl.scatter` and `pl.embedding` have a new `gene_symbols` argument with the same functionality as in scanpy.
- `tl.mofa` has a new `train_kwargs` argument for more detailed control over training.
- `tl.mofa` now accepts `MuData` objects with `axis=1`. In this case, the contained `AnnData`s are treated as groups
  and `group_col` is used to group the features into views.

### Changed

- muon now requires Python 3.12 or newer.
- `pp`, `tl`, `pl`, `atac.pp`, `atac.tl`, `atac.pl` and `prot.pp` are now regular submodules,
  so they can be imported directly (e.g. `from muon.pp import neighbors`).
- The `use_raw` argument of `muon.pl.scatter` and `muon.pl.embedding` can no longer be `None`, it must be either `True` or `False`.
  This leads to more predictable plotting behavior.
- The arguments `layer` and `use_raw` of `muon.pl.scatter` and `muon.pl.embedding` can be specified individually for each modality by passing dictionaries.
- `muon.atac.tl.count_fragments_features` now defaults to counting fragments instead of reads.
- `muon.atac.tl.scopen` gained arguments `random_state`, `init`, `impute`, `from_layer` and `to_layer` to control more aspects of the algorithm
  and dropped arguments `min_rho` and `max_rho`, since those are no longer accepted by the latest scOpen.

### Deprecated

- `muon.tl.louvain`. Use `muon.tl.leiden` instead.

### Fixed

- `muon.atac.tl.tss_enrichment` no longer fails with anndata 0.13, which removed the `dtype` argument of `AnnData`.
- `muon.atac.tl.add_peak_annotation_gene_names` now raises a clear error instead of failing with an
  `AttributeError` when called on an `AnnData` without `gene_names`.
- `muon.pp.filter_obs` and `muon.pp.filter_var` now raise a clear error when a function is required but not provided.
- Selecting an `.obsm` component with a non-integer index (e.g. `X_umap:abc`) now raises a clear error.
- Avoid a `FutureWarning` on import by querying the scanpy version via `importlib.metadata.version`
  instead of the deprecated `scanpy.__version__`.
- `muon.tl.leiden` now correctly sets the seed with `random_state=0`.
- `muon.pl.embedding` no longer mutates its input when a layer is used.
- `muon.atac.tl.count_fragments_features` now correctly processes the `strand` column in the given features.
- `muon.atac.pp.scopen` now works with the latest version of scOpen.
- `muon.pp.l2norm` now works when `rep` is explicitly set but `n_pcs` is left at default.

## [0.1.9]

### Fixed

- Fix a regression in `muon.prot.pp.clr` introduced in v0.1.8.

## [0.1.8]

### Added

- `muon.prot.pp.dsb` implements `scale_factor` and `quantile_clipping` options, matching the R package.
- `muon.prot.pp.clr` now supports multiple flavors, matching different implementations of CLR used in Seurat and publications.

### Changed

- `muon.prot.pp.dsb` uses `ddof=1` in standard deviation calculation to match the R behavior.
- Enable compatibility of in-place filtering with anndata 0.13.

### Fixed

- `muon.atac.tl.add_peak_annotation` no longer crashes when given empty distance values.
- `muon.pp.neighbors` now works when given sparse matrices.
- `muon.pp.neighbors` no longer crashes when multiple cells have identical coordinates.
- `muon.prot.pp.dsb` no longer overflows for large datasets.

## [0.1.7]

### Added

- Prepare to count unique fragments in `muon.atac.tl.count_fragments_features` from the next version.

### Changed

- Enable compatibility of in-place filtering with the latest anndata releases.
- Improve `muon.pl.scatter`.

### Fixed

- `muon.pp.tfidf` when using data from a layer.
- Fix custom chromosome names in `muon.atac.tl.count_fragments_features`.

## [0.1.6]

### Changed

- Compatibility with scanpy 1.10.
- Extend `l2norm` to sparse inputs.

## [0.1.5]

### Fixed

- Handling and saving colour palettes in MuData for categorical and continuous variables in `muon.pl.embedding`.
- Using sparse matrices in the MOFA interface to combine modalities with missing samples in `muon.tl.mofa`.
- Error messages and mixing metadata and features when plotting across modalities with `muon.pl.embedding`.

## [0.1.4]

### Added

- `muon.atac.pl.fragment_histogram` and `muon.pl.histogram` now have save/show arguments.
- `muon.atac.tl.count_fragments_features` now has a `stranded` argument.

### Changed

- `muon.pl.embedding` now saves the colour palette in `.uns`.
- Support for numpy 1.24 and newer scanpy versions.

### Fixed

- `muon.pp.intersect_obs` now works for modalities that have no `.X`.
- `muon.atac.tl.nucleosome_signal` now works on more `pysam` setups.

## [0.1.3]

### Added

- MOFA can now be run in the stochastic mode (SVI) using the new arguments for `muon.tl.mofa`.
- MOFA model weights can be visualized with `muon.pl.mofa_loadings`.
- New plots such as `muon.pl.scatter`.
- Layers can be defined as `{modality: layer}` in `muon.pl.embedding`.

### Changed

- Improvements to the TF-IDF normalisation interface including view handling.
- Dependencies such as `pysam` and `scikit-learn` are handled better.

## [0.1.2]

### Fixed

- In-place filtering functions (`muon.pp.filter_obs` and `muon.pp.filter_var`) can now be run one
  after another without requiring `mudata.MuData.update`.

## [0.1.1]

### Added

- The ATAC module can now handle fragments files with barcodes different from `obs_names`.
- Support for `atac_peak_annotation.tsv` files produced by Cell Ranger ARC 2.0.0.

### Changed

- `MuData` is now provided [as a separate package](https://mudata.scverse.org/) and is a hard dependency of `muon`.

### Fixed

- Reading `.h5mu` files in backed mode when modalities have `.raw` attributes.
- `SNF` functionality (`muon.tl.snf`).
- coloring plots by `var_names` present in `.raw` but not in the root `AnnData`.

## [0.1.0]

### Added

- Initial `muon` release with `MuData`, `atac` and `prot` submodules, and multi-omics integration with
  MOFA (`muon.tl.mofa`) and WNN (`muon.pp.neighbors`).

[0.2.2]: https://github.com/scverse/muon/releases/tag/v0.2.2
[0.2.1]: https://github.com/scverse/muon/releases/tag/v0.2.1
[0.2.0]: https://github.com/scverse/muon/releases/tag/v0.2.0
[0.1.9]: https://github.com/scverse/muon/releases/tag/v0.1.9
[0.1.8]: https://github.com/scverse/muon/releases/tag/v0.1.8
[0.1.7]: https://github.com/scverse/muon/releases/tag/v0.1.7
[0.1.6]: https://github.com/scverse/muon/releases/tag/v0.1.6
[0.1.5]: https://github.com/scverse/muon/releases/tag/v0.1.5
[0.1.4]: https://github.com/scverse/muon/releases/tag/v0.1.4
[0.1.3]: https://github.com/scverse/muon/releases/tag/v0.1.3
[0.1.2]: https://github.com/scverse/muon/releases/tag/v0.1.2
[0.1.1]: https://github.com/scverse/muon/releases/tag/v0.1.1
[0.1.0]: https://github.com/scverse/muon/releases/tag/v0.1.0
