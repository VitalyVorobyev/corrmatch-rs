//! Scoring kernels.
//!
//! There is one implementation per pixel type, written as plain slice loops the
//! compiler vectorizes. With the `simd` feature each kernel is additionally
//! compiled for newer instruction sets and the best version is picked at run
//! time. For integer pixels both variants return identical bits because all
//! sums are exact.

pub(crate) mod scan;
#[cfg(test)]
mod tests;
pub(crate) mod window;

use crate::image::ImageView;
use crate::pixel::sealed::{Sample, WindowRow};
use crate::template::plan::TemplatePlan;
#[cfg(feature = "simd")]
use multiversion::multiversion;
use std::ops::AddAssign;

/// Matching metric.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Metric {
    /// Zero-mean normalized cross-correlation, in `[-1, 1]`. Invariant to
    /// linear brightness and contrast changes.
    Zncc,
    /// Negative mean squared difference per template pixel; 0 is a perfect match.
    Ssd,
}

/// Template sums that enter every score.
#[derive(Clone, Copy, Debug)]
pub struct TemplateStats {
    /// Number of template pixels.
    pub count: f64,
    /// `ΣT`.
    pub sum: f64,
    /// `ΣT²`.
    pub sumsq: f64,
    /// `n·ΣT² - (ΣT)²`, i.e. `n²` times the variance.
    pub scatter: f64,
}

/// Scores from exact (or `f64`) sums. `rel_floor` rejects windows whose
/// variance is indistinguishable from accumulated rounding.
#[inline(always)]
fn zncc_body<S: Copy>(
    stats: &TemplateStats,
    min_variance: f64,
    rel_floor: f64,
    sums: WindowRow<'_, S>,
    out: &mut [f32],
    to_f64: impl Fn(S) -> f64,
) {
    let n = stats.count;
    let min_scatter = min_variance * n * n;
    for (((out, &sum), &sumsq), &dot) in out.iter_mut().zip(sums.sum).zip(sums.sumsq).zip(sums.dot)
    {
        let sum = to_f64(sum);
        let scatter = n * to_f64(sumsq) - sum * sum;
        let covariance = n * to_f64(dot) - sum * stats.sum;
        let score = (covariance / (scatter * stats.scatter).sqrt()).clamp(-1.0, 1.0) as f32;
        let valid = scatter > min_scatter && scatter > rel_floor * sum * sum;
        *out = if valid { score } else { f32::NEG_INFINITY };
    }
}

#[inline(always)]
fn ssd_body<S: Copy>(
    stats: &TemplateStats,
    sums: WindowRow<'_, S>,
    out: &mut [f32],
    to_f64: impl Fn(S) -> f64,
) {
    for ((out, &sumsq), &dot) in out.iter_mut().zip(sums.sumsq).zip(sums.dot) {
        let sse = to_f64(sumsq) - 2.0 * to_f64(dot) + stats.sumsq;
        *out = -(sse.max(0.0) / stats.count) as f32;
    }
}

/// Generates [`Sample`] for a pixel type.
///
/// The dispatched functions must be concrete, and everything they call must be
/// `inline(always)` so that it is compiled for the selected instruction set.
macro_rules! impl_sample {
    (
        $module:ident, $pixel:ty, sum: $sum:ty, wide: $wide:ty,
        exact: $exact:expr, quantization_std: $qstd:expr, rel_floor: $floor:expr,
        is_finite: $finite:expr, from_f32: $from:expr, correlate: $correlate:path,
        round: $round:expr
    ) => {
        mod $module {
            use super::*;

            #[cfg_attr(feature = "simd", multiversion(targets = "simd"))]
            pub(super) fn prefix_sums(row: &[$pixel], sum: &mut [$sum], sumsq: &mut [$sum]) {
                let (mut s, mut q) = (<$sum>::default(), <$sum>::default());
                sum[0] = s;
                sumsq[0] = q;
                for ((&v, sum), sumsq) in row.iter().zip(&mut sum[1..]).zip(&mut sumsq[1..]) {
                    let v = <$sum>::from(v);
                    s += v;
                    q += v * v;
                    *sum = s;
                    *sumsq = q;
                }
            }

            #[cfg_attr(feature = "simd", multiversion(targets = "simd"))]
            pub(super) fn correlate_row(
                image: ImageView<'_, $pixel>,
                plan: &TemplatePlan<$pixel>,
                x0: usize,
                y: usize,
                out: &mut [$sum],
            ) {
                $correlate(image, plan, x0, y, out);
            }

            #[cfg_attr(feature = "simd", multiversion(targets = "simd"))]
            pub(super) fn zncc_row(
                stats: &TemplateStats,
                min_variance: f64,
                sums: WindowRow<'_, $sum>,
                out: &mut [f32],
            ) {
                zncc_body(stats, min_variance, $floor, sums, out, |v| v as f64);
            }

            #[cfg_attr(feature = "simd", multiversion(targets = "simd"))]
            pub(super) fn ssd_row(
                stats: &TemplateStats,
                sums: WindowRow<'_, $sum>,
                out: &mut [f32],
            ) {
                ssd_body(stats, sums, out, |v| v as f64);
            }

            #[cfg_attr(feature = "simd", multiversion(targets = "simd"))]
            pub(super) fn halve_row(padded: &[$pixel], out: &mut [$wide]) {
                let ab = padded.chunks_exact(2);
                let cd = padded[2..].chunks_exact(2);
                let three = <$wide>::from(3u8);
                for ((out, ab), cd) in out.iter_mut().zip(ab).zip(cd) {
                    *out = <$wide>::from(ab[0])
                        + three * (<$wide>::from(ab[1]) + <$wide>::from(cd[0]))
                        + <$wide>::from(cd[1]);
                }
            }

            #[cfg_attr(feature = "simd", multiversion(targets = "simd"))]
            pub(super) fn combine_rows(rows: [&[$wide]; 4], out: &mut [$pixel]) {
                let three = <$wide>::from(3u8);
                let round = $round;
                let [a, b, c, d] = rows;
                for ((((out, &a), &b), &c), &d) in out.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                    *out = round(a + three * (b + c) + d);
                }
            }
        }

        impl Sample for $pixel {
            type Sum = $sum;
            type Wide = $wide;
            const EXACT: bool = $exact;
            const QUANTIZATION_STD: f64 = $qstd;

            #[inline]
            fn to_f32(self) -> f32 {
                self.into()
            }

            #[inline]
            fn from_f32(value: f32) -> Self {
                $from(value)
            }

            #[inline]
            fn is_finite(self) -> bool {
                $finite(self)
            }

            fn prefix_sums(row: &[Self], sum: &mut [$sum], sumsq: &mut [$sum]) {
                $module::prefix_sums(row, sum, sumsq);
            }

            fn correlate_row(
                image: ImageView<'_, Self>,
                plan: &TemplatePlan<Self>,
                x0: usize,
                y: usize,
                out: &mut [$sum],
            ) {
                $module::correlate_row(image, plan, x0, y, out);
            }

            fn score_row(
                metric: Metric,
                stats: &TemplateStats,
                min_variance: f64,
                sums: WindowRow<'_, $sum>,
                out: &mut [f32],
            ) {
                match metric {
                    Metric::Zncc => $module::zncc_row(stats, min_variance, sums, out),
                    Metric::Ssd => $module::ssd_row(stats, sums, out),
                }
            }

            fn halve_row(padded: &[Self], out: &mut [$wide]) {
                $module::halve_row(padded, out);
            }

            fn combine_rows(rows: [&[$wide]; 4], out: &mut [Self]) {
                $module::combine_rows(rows, out);
            }
        }
    };
}

/// Correlates run by run, one placement after the other: the fastest order for
/// integers when runs are long or placements few.
#[inline(always)]
fn correlate_runs<P: Copy>(
    image: ImageView<'_, P>,
    plan: &TemplatePlan<P>,
    x0: usize,
    y: usize,
    out: &mut [u64],
    dot: impl Fn(&[P], &[P]) -> u64,
) {
    out.fill(0);
    for run in plan.runs() {
        let row = image
            .row(y + run.y as usize)
            .expect("placement fits the image");
        let row = &row[x0 + run.x as usize..];
        let tpl = plan.run_pixels(run);
        for (i, out) in out.iter_mut().enumerate() {
            *out += dot(&row[i..i + tpl.len()], tpl);
        }
    }
}

/// Correlates `N` neighbouring placements at once, multiplying each template
/// pixel with `N` image pixels: the fastest order when runs are short.
///
/// `flush` moves the partial sums `A` into the result before they can overflow,
/// given the number of pixels they hold and the length of the next run.
/// Requires `out.len() >= N`. The sum for a placement does not depend on `N` or
/// on where a group starts, so the last group may overlap the one before it.
#[inline(always)]
fn correlate_groups<const N: usize, P, A, S>(
    image: ImageView<'_, P>,
    plan: &TemplatePlan<P>,
    x0: usize,
    y: usize,
    out: &mut [S],
    flush: impl Fn(usize, usize) -> bool,
    product: impl Fn(P, P) -> A,
) where
    P: Copy,
    A: Copy + Default + AddAssign,
    S: Copy + Default + AddAssign + From<A>,
{
    let last = out.len() - N;
    for i in (0..last).step_by(N).chain([last]) {
        let mut total = [S::default(); N];
        let mut partial = [A::default(); N];
        let mut held = 0;
        for run in plan.runs() {
            let tpl = plan.run_pixels(run);
            if flush(held, tpl.len()) {
                for (total, partial) in total.iter_mut().zip(&mut partial) {
                    *total += S::from(std::mem::take(partial));
                }
                held = 0;
            }
            held += tpl.len();
            let row = image
                .row(y + run.y as usize)
                .expect("placement fits the image");
            let row = &row[x0 + i + run.x as usize..][..tpl.len() + N - 1];
            for (window, &tpl) in row.windows(N).zip(tpl) {
                let window: &[P; N] = window.try_into().expect("window of N pixels");
                for (partial, &pixel) in partial.iter_mut().zip(window) {
                    *partial += product(pixel, tpl);
                }
            }
        }
        for ((out, total), partial) in out[i..i + N].iter_mut().zip(total).zip(partial) {
            *out = total;
            *out += S::from(partial);
        }
    }
}

#[inline(always)]
fn correlate_u8(
    image: ImageView<'_, u8>,
    plan: &TemplatePlan<u8>,
    x0: usize,
    y: usize,
    out: &mut [u64],
) {
    /// This many products of `u8` fit in `u32`.
    const MAX_TERMS: usize = 1 << 16;
    const GROUP: usize = 32;
    if out.len() >= GROUP && plan.has_short_runs(32, MAX_TERMS) {
        let flush = |held, next| held + next > MAX_TERMS;
        correlate_groups::<GROUP, _, u32, _>(image, plan, x0, y, out, flush, |a, b| {
            u32::from(u16::from(a) * u16::from(b))
        });
        return;
    }
    correlate_runs(image, plan, x0, y, out, |a, b| {
        a.chunks(MAX_TERMS)
            .zip(b.chunks(MAX_TERMS))
            .map(|(a, b)| {
                let products = a.iter().zip(b).map(|(&a, &b)| u32::from(a) * u32::from(b));
                u64::from(products.sum::<u32>())
            })
            .sum()
    });
}

#[inline(always)]
fn correlate_u16(
    image: ImageView<'_, u16>,
    plan: &TemplatePlan<u16>,
    x0: usize,
    y: usize,
    out: &mut [u64],
) {
    correlate_runs(image, plan, x0, y, out, |a, b| {
        let products = a.iter().zip(b).map(|(&a, &b)| u32::from(a) * u32::from(b));
        products.map(u64::from).sum()
    });
}

/// `f32` sums depend on the order of additions. Here every placement adds up its
/// pixels in scan order, whatever the group size.
#[inline(always)]
fn correlate_f32(
    image: ImageView<'_, f32>,
    plan: &TemplatePlan<f32>,
    x0: usize,
    y: usize,
    out: &mut [f64],
) {
    let product = |a, b| f64::from(a) * f64::from(b);
    let never = |_, _| false;
    match out.len() {
        0 => {}
        1..8 => correlate_groups::<1, _, f64, _>(image, plan, x0, y, out, never, product),
        8..16 => correlate_groups::<8, _, f64, _>(image, plan, x0, y, out, never, product),
        _ => correlate_groups::<16, _, f64, _>(image, plan, x0, y, out, never, product),
    }
}

impl_sample!(
    kernels_u8, u8, sum: u64, wide: u16,
    exact: true, quantization_std: 0.5, rel_floor: 0.0,
    is_finite: |_| true,
    from_f32: |v: f32| v.round() as u8,
    correlate: correlate_u8,
    round: |v: u16| ((v + 32) >> 6) as u8
);
impl_sample!(
    kernels_u16, u16, sum: u64, wide: u32,
    exact: true, quantization_std: 0.5, rel_floor: 0.0,
    is_finite: |_| true,
    from_f32: |v: f32| v.round() as u16,
    correlate: correlate_u16,
    round: |v: u32| ((v + 32) >> 6) as u16
);
impl_sample!(
    kernels_f32, f32, sum: f64, wide: f32,
    exact: false, quantization_std: 0.0, rel_floor: 1e-12,
    is_finite: f32::is_finite,
    from_f32: |v: f32| v,
    correlate: correlate_f32,
    round: |v: f32| v * (1.0 / 64.0)
);
