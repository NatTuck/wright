use std::num::NonZeroU32;

use pyo3::exceptions::{PyAttributeError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBool;

use crate::cache::CacheLayout;

fn positive_u32(name: &str, value: Option<u32>) -> PyResult<Option<NonZeroU32>> {
    value
        .map(|value| {
            NonZeroU32::new(value)
                .ok_or_else(|| PyValueError::new_err(format!("{name} must be positive")))
        })
        .transpose()
}

/// Frozen scheduling limits and persistent-resource declarations for a runner.
///
/// Runners without special requirements may omit `runner_config` entirely.
#[pyclass(frozen, module = "resin._resin", skip_from_py_object)]
#[derive(Default)]
pub(crate) struct RunnerConfig {
    pub(super) max_batch_tokens: Option<NonZeroU32>,
    pub(super) prefill_chunk_size: Option<NonZeroU32>,
    pub(super) continuation_prefill: bool,
    pub(super) cache_write_lookahead_tokens: u32,
    pub(super) cache_layout: Option<Py<CacheLayout>>,
    pub(super) max_speculative_rows: Option<u32>,
    pub(super) continuation_extension: Option<NonZeroU32>,
    pub(super) draft_tokens: u32,
    pub(super) prefill_rows_per_step: Option<NonZeroU32>,
    pub(super) unrounded_single_chunk_prefill: bool,
}

impl RunnerConfig {
    fn clone_ref(&self, py: Python<'_>) -> Self {
        Self {
            max_batch_tokens: self.max_batch_tokens,
            prefill_chunk_size: self.prefill_chunk_size,
            continuation_prefill: self.continuation_prefill,
            cache_write_lookahead_tokens: self.cache_write_lookahead_tokens,
            cache_layout: self
                .cache_layout
                .as_ref()
                .map(|layout| layout.clone_ref(py)),
            max_speculative_rows: self.max_speculative_rows,
            continuation_extension: self.continuation_extension,
            draft_tokens: self.draft_tokens,
            prefill_rows_per_step: self.prefill_rows_per_step,
            unrounded_single_chunk_prefill: self.unrounded_single_chunk_prefill,
        }
    }
}

#[pymethods]
impl RunnerConfig {
    #[new]
    #[pyo3(signature = (
        *,
        max_batch_tokens = None,
        prefill_chunk_size = None,
        continuation_prefill = false,
        cache_write_lookahead_tokens = 0,
        cache_layout = None,
        max_speculative_rows = None,
        continuation_extension = None,
        draft_tokens = 0,
        prefill_rows_per_step = None,
        unrounded_single_chunk_prefill = false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        _py: Python<'_>,
        max_batch_tokens: Option<u32>,
        prefill_chunk_size: Option<u32>,
        continuation_prefill: bool,
        cache_write_lookahead_tokens: u32,
        cache_layout: Option<Py<CacheLayout>>,
        max_speculative_rows: Option<u32>,
        continuation_extension: Option<u32>,
        draft_tokens: u32,
        prefill_rows_per_step: Option<u32>,
        unrounded_single_chunk_prefill: bool,
    ) -> PyResult<Self> {
        if cache_write_lookahead_tokens > 0 && cache_layout.is_none() {
            return Err(PyValueError::new_err(
                "cache_write_lookahead_tokens requires cache_layout",
            ));
        }
        Ok(Self {
            max_batch_tokens: positive_u32("max_batch_tokens", max_batch_tokens)?,
            prefill_chunk_size: positive_u32("prefill_chunk_size", prefill_chunk_size)?,
            continuation_prefill,
            cache_write_lookahead_tokens,
            cache_layout,
            max_speculative_rows,
            continuation_extension: positive_u32("continuation_extension", continuation_extension)?,
            draft_tokens,
            prefill_rows_per_step: positive_u32("prefill_rows_per_step", prefill_rows_per_step)?,
            unrounded_single_chunk_prefill,
        })
    }

    /// Drafts a speculative decode step verifies for each row (0: no speculation).
    /// The HTTP log's verify-launch lines count acceptance against it.
    #[getter]
    fn draft_tokens(&self) -> u32 {
        self.draft_tokens
    }

    #[getter]
    fn max_batch_tokens(&self) -> Option<u32> {
        self.max_batch_tokens.map(NonZeroU32::get)
    }

    #[getter]
    fn prefill_chunk_size(&self) -> Option<u32> {
        self.prefill_chunk_size.map(NonZeroU32::get)
    }

    #[getter]
    fn continuation_prefill(&self) -> bool {
        self.continuation_prefill
    }

    #[getter]
    fn cache_write_lookahead_tokens(&self) -> u32 {
        self.cache_write_lookahead_tokens
    }

    /// Decode steps with more rows than this do not speculate (one token a row).
    #[getter]
    fn max_speculative_rows(&self) -> Option<u32> {
        self.max_speculative_rows
    }

    /// The most rows one PREFILL step may carry (None: the batch limit).
    ///
    /// A runner that serves a prefill row as a unit it cannot share declares one here. The DeepSeek-V4.1
    /// CP4 runner is the live case: a round is ONE row, so a step carrying two rows cannot be a round, and
    /// the only other answer the executor has is the ordinary full-layer path -- a silent substitution of a
    /// different implementation. The cap therefore lives on the runner, not on a launcher: a launcher that
    /// forgot it would reintroduce the delegation.
    #[getter]
    fn prefill_rows_per_step(&self) -> Option<u32> {
        self.prefill_rows_per_step.map(NonZeroU32::get)
    }

    /// Keep a prompt that fits one chunk at its whole length instead of rounding the row down to a
    /// checkpoint. The DeepSeek-V4.1 CP4 runner sets it: a round's row is the prompt end (a 2048-token
    /// prompt at start 0 is one padded round), and rounding it down to 1792 would leave a 256-token tail
    /// row. Default false: the ordinary path keeps the rounding so a repeat hits the single-row
    /// prompt's checkpoint.
    #[getter]
    fn unrounded_single_chunk_prefill(&self) -> bool {
        self.unrounded_single_chunk_prefill
    }

    /// Decode continuations may cross cache blocks (pages leased in place); a
    /// chain still ends where a row reaches a multiple of this many tokens, so
    /// that prefixes can be published. None: continuations stay within a block.
    #[getter]
    fn continuation_extension(&self) -> Option<u32> {
        self.continuation_extension.map(NonZeroU32::get)
    }

    #[getter]
    fn cache_layout(&self, py: Python<'_>) -> Option<Py<CacheLayout>> {
        self.cache_layout
            .as_ref()
            .map(|layout| layout.clone_ref(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "RunnerConfig(max_batch_tokens={:?}, prefill_chunk_size={:?}, continuation_prefill={}, cache_write_lookahead_tokens={}, cache={}, max_speculative_rows={:?}, continuation_extension={:?}, prefill_rows_per_step={:?}, unrounded_single_chunk_prefill={})",
            self.max_batch_tokens(),
            self.prefill_chunk_size(),
            self.continuation_prefill,
            self.cache_write_lookahead_tokens,
            self.cache_layout.is_some(),
            self.max_speculative_rows,
            self.continuation_extension(),
            self.prefill_rows_per_step(),
            self.unrounded_single_chunk_prefill,
        )
    }
}

/// Concrete Engine-owned resource identities passed to `bind_resources`.
#[pyclass(frozen, module = "resin._resin", skip_from_py_object)]
pub(crate) struct ResourceBinding {
    cache_pool_id: Option<u64>,
    cache_layout: Option<Py<CacheLayout>>,
}

#[pymethods]
impl ResourceBinding {
    #[getter]
    fn cache_pool_id(&self) -> Option<u64> {
        self.cache_pool_id
    }

    #[getter]
    fn cache_layout(&self, py: Python<'_>) -> Option<Py<CacheLayout>> {
        self.cache_layout
            .as_ref()
            .map(|layout| layout.clone_ref(py))
    }

    fn __repr__(&self) -> String {
        format!("ResourceBinding(cache_pool_id={:?})", self.cache_pool_id)
    }
}

pub(super) struct ResolvedRunnerConfig {
    pub(super) config: RunnerConfig,
    binder: Option<Py<PyAny>>,
}

pub(super) fn optional_runner_callable(
    py: Python<'_>,
    runner: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Option<Py<PyAny>>> {
    match runner.getattr(name) {
        Ok(value) if value.is_callable() => Ok(Some(value.unbind())),
        Ok(_) => Err(PyTypeError::new_err(format!(
            "runner.{name} must be callable"
        ))),
        Err(error) if error.is_instance_of::<PyAttributeError>(py) => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) fn runner_error_is_post_accept(py: Python<'_>, error: &PyErr) -> bool {
    match error.value(py).getattr("_resin_post_accept") {
        Ok(marker) => marker.is(PyBool::new(py, true)),
        Err(marker_error) if marker_error.is_instance_of::<PyAttributeError>(py) => false,
        // Failure to inspect an explicitly raised exception cannot justify
        // returning native resources to allocators which may still be in use.
        Err(_) => true,
    }
}

/// The plan rows a runner refused (`_resin_failed_rows` on its exception): a rejected plan error
/// that names rows fails exactly those requests and keeps the rest, so a row the runner cannot
/// execute costs one request rather than the batch and the serving process. A marker that is not a
/// list of rows is the runner's bug: it fails loudly, because a silent fallback here is the process
/// kill the marker exists to prevent.
pub(super) fn runner_error_failed_rows(py: Python<'_>, error: &PyErr) -> PyResult<Vec<usize>> {
    let Ok(marker) = error.value(py).getattr("_resin_failed_rows") else {
        return Ok(Vec::new());
    };
    if marker.is_none() {
        return Ok(Vec::new());
    }
    marker
        .extract::<Vec<usize>>()
        .map_err(|_| {
            PyRuntimeError::new_err(format!(
                "_resin_failed_rows must be a list of row indices, not {marker}"
            ))
        })
}

pub(super) fn resolve_runner_contract(
    py: Python<'_>,
    runner: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Option<Py<PyAny>>)> {
    let forward = optional_runner_callable(py, runner, "forward")?
        .ok_or_else(|| PyTypeError::new_err("runner must define callable forward"))?;
    Ok((forward, optional_runner_callable(py, runner, "release")?))
}

pub(super) fn resolve_runner_config(
    py: Python<'_>,
    runner: &Bound<'_, PyAny>,
) -> PyResult<ResolvedRunnerConfig> {
    let config = match runner.getattr("runner_config") {
        Ok(config) => config
            .cast::<RunnerConfig>()
            .map_err(|_| {
                PyTypeError::new_err("runner.runner_config must be exactly a RunnerConfig")
            })?
            .borrow()
            .clone_ref(py),
        Err(error) if error.is_instance_of::<PyAttributeError>(py) => RunnerConfig::default(),
        Err(error) => return Err(error),
    };
    let has_resources = config.cache_layout.is_some();
    let binder = has_resources
        .then(|| optional_runner_callable(py, runner, "bind_resources"))
        .transpose()?
        .flatten();
    if has_resources && binder.is_none() {
        return Err(PyTypeError::new_err(
            "runner.runner_config declares resources but runner.bind_resources is missing",
        ));
    }
    Ok(ResolvedRunnerConfig { config, binder })
}

pub(super) fn bind_runner_resources(
    py: Python<'_>,
    resolved: ResolvedRunnerConfig,
    cache_pool_id: Option<u64>,
) -> PyResult<RunnerConfig> {
    let ResolvedRunnerConfig { config, binder } = resolved;
    if config.cache_layout.is_some() != cache_pool_id.is_some() {
        return Err(PyRuntimeError::new_err(
            "runner cache declaration and native cache pool disagree",
        ));
    }
    let Some(binder) = binder else {
        debug_assert!(cache_pool_id.is_none());
        return Ok(config);
    };
    let binding = Py::new(
        py,
        ResourceBinding {
            cache_pool_id,
            cache_layout: config
                .cache_layout
                .as_ref()
                .map(|layout| layout.clone_ref(py)),
        },
    )?;
    let acknowledgement = binder.bind(py).call1((binding,))?;
    if !acknowledgement.is_none() {
        return Err(PyTypeError::new_err(
            "runner.bind_resources must return None",
        ));
    }
    Ok(config)
}
