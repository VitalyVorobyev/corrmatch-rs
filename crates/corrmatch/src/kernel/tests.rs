//! Every kernel against a naive reference written straight from the definition.

use crate::image::pyramid::halve;
use crate::image::ImageView;
use crate::kernel::scan::{Placements, ScoreParams, Scorer};
use crate::kernel::window::WindowSums;
use crate::kernel::Metric;
use crate::pixel::sealed::Sample;
use crate::pixel::Pixel;
use crate::template::plan::TemplatePlan;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

struct Case<P> {
    data: Vec<P>,
    width: usize,
    height: usize,
    stride: usize,
    template: Vec<P>,
    mask: Vec<u8>,
    size: (usize, usize),
}

/// Pixels on the image grid `v / scale`, with saturated and flat areas mixed in.
fn random_case<P: Pixel>(rng: &mut StdRng, max: f32, full_mask: bool) -> Case<P> {
    let size = (rng.random_range(1..70), rng.random_range(1..20));
    let width = size.0 + rng.random_range(0..90);
    let height = size.1 + rng.random_range(0..12);
    let stride = width + rng.random_range(0..5);
    let mut pixels = |n: usize| -> Vec<P> {
        (0..n)
            .map(|_| match rng.random_range(0..4) {
                0 => P::from_f32(max),
                1 => P::from_f32(0.0),
                _ => P::from_f32(if max > 1.0 {
                    (rng.random::<f32>() * max).floor()
                } else {
                    rng.random::<f32>() * max
                }),
            })
            .collect()
    };
    let data = pixels((height - 1) * stride + width);
    let template = pixels(size.0 * size.1);
    let mut mask: Vec<u8> = (0..size.0 * size.1)
        .map(|_| u8::from(full_mask || rng.random_range(0..5) > 0))
        .collect();
    mask[size.0 * size.1 / 2] = 1;
    Case {
        data,
        width,
        height,
        stride,
        template,
        mask,
        size,
    }
}

fn naive_score<P: Pixel>(case: &Case<P>, metric: Metric, x: usize, y: usize) -> f32 {
    let (mut n, mut i1, mut i2, mut t1, mut t2, mut it) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
    for ty in 0..case.size.1 {
        for tx in 0..case.size.0 {
            if case.mask[ty * case.size.0 + tx] == 0 {
                continue;
            }
            let i = f64::from(case.data[(y + ty) * case.stride + x + tx].to_f32());
            let t = f64::from(case.template[ty * case.size.0 + tx].to_f32());
            n += 1.0;
            i1 += i;
            i2 += i * i;
            t1 += t;
            t2 += t * t;
            it += i * t;
        }
    }
    match metric {
        Metric::Zncc => {
            let (var_i, var_t) = (n * i2 - i1 * i1, n * t2 - t1 * t1);
            if var_i <= 0.0 || var_t <= 0.0 {
                return f32::NEG_INFINITY;
            }
            ((n * it - i1 * t1) / (var_i * var_t).sqrt()).clamp(-1.0, 1.0) as f32
        }
        Metric::Ssd => -((i2 - 2.0 * it + t2) / n) as f32,
    }
}

/// Values are integers below 2^16, so even the naive `f64` sums are exact and
/// integer kernels must agree with them to the last bit.
fn check_scores<P: Pixel>(max: f32, tolerance: f32) {
    let mut rng = StdRng::seed_from_u64(7);
    for round in 0..120 {
        let full_mask = round % 2 == 0;
        let case = random_case::<P>(&mut rng, max, full_mask);
        let image = ImageView::new(&case.data, case.width, case.height, case.stride).unwrap();
        let template = ImageView::from_slice(&case.template, case.size.0, case.size.1).unwrap();
        let plan = TemplatePlan::from_mask(template, &case.mask).unwrap();
        let (ox, oy) = (plan.origin().0 as usize, plan.origin().1 as usize);
        let count = case.width - case.size.0 + 1;
        for cumulative in [false, true] {
            if cumulative && !plan.is_rectangle() {
                continue;
            }
            let sums = WindowSums::build(image, (0, 0), (case.width, case.height), cumulative);
            for metric in [Metric::Zncc, Metric::Ssd] {
                let scorer = Scorer {
                    image,
                    sums: &sums,
                    plan: &plan,
                    params: ScoreParams {
                        metric,
                        min_variance: 0.0,
                    },
                };
                let mut out = vec![0.0; count];
                for y in 0..=case.height - case.size.1 {
                    scorer.score_row(ox, y + oy, &mut scorer.buffers(count), &mut out);
                    for (x, &score) in out.iter().enumerate() {
                        let expected = naive_score(&case, metric, x, y);
                        let close = score == expected
                            || (score - expected).abs() <= tolerance * expected.abs().max(1.0);
                        assert!(close, "{metric:?} at {x},{y}: {score} != {expected}");
                    }
                }
            }
        }
    }
}

#[test]
fn u8_scores_are_exact() {
    check_scores::<u8>(255.0, 0.0);
}

#[test]
fn u16_scores_are_exact() {
    check_scores::<u16>(65535.0, 0.0);
}

#[test]
fn f32_scores_match_the_reference() {
    check_scores::<f32>(1000.0, 1e-6);
}

/// Scoring one placement uses another code path than scoring a long row.
#[test]
fn scores_do_not_depend_on_the_region_or_on_neighbouring_placements() {
    check_single_placements::<u8>(255.0);
    check_single_placements::<u16>(65535.0);
    check_single_placements::<f32>(0.37);
}

/// More saturated pixels than fit into one 32-bit partial sum.
#[test]
fn large_saturated_masks_do_not_overflow() {
    const SIDE: usize = 420;
    const WIDTH: usize = SIDE + 40;
    let mut data = vec![255u8; WIDTH * SIDE];
    data[0] = 0;
    let image = ImageView::from_slice(&data, WIDTH, SIDE).unwrap();
    let mask: Vec<u8> = (0..SIDE * SIDE)
        .map(|i| u8::from(i % SIDE % 4 != 3))
        .collect();
    let template = vec![255u8; SIDE * SIDE];
    let template = ImageView::from_slice(&template, SIDE, SIDE).unwrap();
    let plan = TemplatePlan::from_mask(template, &mask).unwrap();
    let pixels = mask.iter().map(|&m| u64::from(m)).sum::<u64>();
    assert!(pixels > 2 << 16);
    let mut dot = [0u64; 41];
    u8::correlate_row(image, &plan, 0, 0, &mut dot);
    assert_eq!(dot[0], (pixels - 1) * 255 * 255);
    assert!(dot[1..].iter().all(|&v| v == pixels * 255 * 255));
}

fn check_single_placements<P: Pixel>(max: f32) {
    let mut rng = StdRng::seed_from_u64(8);
    for _ in 0..60 {
        let case = random_case::<P>(&mut rng, max, false);
        let image = ImageView::new(&case.data, case.width, case.height, case.stride).unwrap();
        let template = ImageView::from_slice(&case.template, case.size.0, case.size.1).unwrap();
        let plan = TemplatePlan::from_mask(template, &case.mask).unwrap();
        let params = ScoreParams {
            metric: Metric::Zncc,
            min_variance: 0.0,
        };
        let count = case.width - plan.width() + 1;
        let whole = WindowSums::build(image, (0, 0), (case.width, case.height), false);
        let mut row = vec![0.0; count];
        let scorer = Scorer {
            image,
            sums: &whole,
            plan: &plan,
            params,
        };
        let y = case.height - plan.height();
        scorer.score_row(0, y, &mut scorer.buffers(count), &mut row);
        for (x, &expected) in row.iter().enumerate() {
            let sums = WindowSums::build(image, (x, y), (plan.width(), plan.height()), false);
            let scorer = Scorer {
                image,
                sums: &sums,
                plan: &plan,
                params,
            };
            let mut score = [0.0];
            scorer.score_row(x, y, &mut scorer.buffers(1), &mut score);
            assert_eq!(score[0], expected);
        }
    }
}

#[test]
fn row_blocks_report_the_same_maxima_as_one_scan() {
    let mut rng = StdRng::seed_from_u64(9);
    // Few grey levels produce plateaus, the difficult case.
    let data: Vec<u8> = (0..60 * 50).map(|_| rng.random_range(0..2) * 100).collect();
    let image = ImageView::from_slice(&data, 60, 50).unwrap();
    let plan = TemplatePlan::from_mask(image.roi(20, 20, 2, 2).unwrap(), &[1; 4]).unwrap();
    let sums = WindowSums::build(image, (0, 0), (60, 50), true);
    let scorer = Scorer {
        image,
        sums: &sums,
        plan: &plan,
        params: ScoreParams {
            metric: Metric::Ssd,
            min_variance: 0.0,
        },
    };
    let area = Placements {
        x0: 3,
        y0: 2,
        x1: 57,
        y1: 47,
    };
    let scan = |rows: (usize, usize)| {
        let mut found = Vec::new();
        scorer.local_maxima(area, rows, |x, y, score| found.push((x, y, score)));
        found
    };
    let whole = scan((2, 47));
    assert!(whole.len() > 20);
    for rows in [1, 2, 7, 16] {
        let blocks: Vec<_> = (2..=47usize)
            .step_by(rows)
            .flat_map(|y| scan((y, (y + rows - 1).min(47))))
            .collect();
        assert_eq!(blocks, whole, "{rows} rows per block");
    }
}

#[test]
fn flat_windows_have_no_zncc_score() {
    let mut data = vec![200u8; 40 * 40];
    data[0] = 0;
    let image = ImageView::from_slice(&data, 40, 40).unwrap();
    let plan = TemplatePlan::from_mask(image.roi(0, 0, 8, 8).unwrap(), &[1; 64]).unwrap();
    let sums = WindowSums::build(image, (0, 0), (40, 40), true);
    let scorer = Scorer {
        image,
        sums: &sums,
        plan: &plan,
        params: ScoreParams {
            metric: Metric::Zncc,
            min_variance: 0.0,
        },
    };
    let mut out = [0.0; 2];
    scorer.score_row(0, 0, &mut scorer.buffers(2), &mut out);
    assert_eq!(out, [1.0, f32::NEG_INFINITY]);
}

fn check_halve<P: Pixel>(max: f32, round: impl Fn(f64) -> f64) {
    let mut rng = StdRng::seed_from_u64(3);
    for _ in 0..60 {
        let (width, height) = (rng.random_range(2..60), rng.random_range(2..12));
        let stride = width + rng.random_range(0..4);
        let data: Vec<P> = (0..height * stride)
            .map(|_| P::from_f32((rng.random::<f32>() * (max + 1.0)).floor().min(max)))
            .collect();
        let out = halve(ImageView::new(&data, width, height, stride).unwrap());
        assert_eq!((out.width(), out.height()), (width / 2, height / 2));
        let at = |x: i64, y: i64| {
            let x = x.clamp(0, width as i64 - 1) as usize;
            let y = y.clamp(0, height as i64 - 1) as usize;
            f64::from(data[y * stride + x].to_f32())
        };
        let taps = [1.0, 3.0, 3.0, 1.0];
        for y in 0..height / 2 {
            for x in 0..width / 2 {
                let mut sum = 0.0;
                for (j, wy) in taps.iter().enumerate() {
                    for (i, wx) in taps.iter().enumerate() {
                        let (sx, sy) = (2 * x + i, 2 * y + j);
                        sum += wx * wy * at(sx as i64 - 1, sy as i64 - 1);
                    }
                }
                let value = f64::from(out.data()[y * out.width() + x].to_f32());
                assert_eq!(value, round(sum / 64.0), "at {x},{y}");
            }
        }
    }
}

#[test]
fn pyramid_filter_is_exact() {
    check_halve::<u8>(255.0, |v| (v + 0.5).floor());
    check_halve::<u16>(65535.0, |v| (v + 0.5).floor());
    check_halve::<f32>(255.0, |v| v);
}
