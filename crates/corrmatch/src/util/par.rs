//! Order-preserving map that optionally runs on the rayon thread pool.

/// Applies `f` to every item and returns the results in input order.
///
/// Runs in parallel if `parallel` is set and the `rayon` feature is enabled.
pub(crate) fn map<T: Send, R: Send>(
    parallel: bool,
    items: Vec<T>,
    f: impl Fn(T) -> R + Send + Sync,
) -> Vec<R> {
    #[cfg(feature = "rayon")]
    if parallel && items.len() > 1 {
        use rayon::prelude::*;
        return items.into_par_iter().map(f).collect();
    }
    let _ = parallel;
    items.into_iter().map(f).collect()
}
