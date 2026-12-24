//! How exact are the positions, angles and scales?
//!
//! Template and image are both evaluated from the same formula, so the true
//! pose is known exactly. Resampling an image would not do: interpolation moves
//! fine detail by up to 0.2 pixels.

mod common;

use common::{observe, quantize, shapes, waves, Field, Rng};
use corrmatch::{
    CompileConfig, ImageView, Match, MatchConfig, Matcher, Metric, Pixel, Region, RotationSearch,
    ScaleSearch, Template,
};

const SIZE: usize = 160;
const NOISE: f32 = 4.0;

#[derive(Clone, Copy, Debug)]
enum Condition {
    Noise,
    /// Darker, with a gradient of 30 grey levels over the object, and noise.
    Lighting,
    /// The corner of another object covers a seventh of this one, and noise.
    Hidden,
}

/// Errors of all trials, sorted: position in pixels, angle in degrees, scale.
struct Errors([Vec<f32>; 3]);

impl Errors {
    fn collect(errors: impl IntoIterator<Item = [f32; 3]>) -> Self {
        let mut sorted = [vec![], vec![], vec![]];
        for error in errors {
            for (list, e) in sorted.iter_mut().zip(error) {
                list.push(e);
            }
        }
        sorted.iter_mut().for_each(|l| l.sort_by(f32::total_cmp));
        Self(sorted)
    }

    fn at(&self, percent: usize) -> [f32; 3] {
        [0, 1, 2].map(|i| self.0[i][(self.0[i].len() - 1) * percent / 100])
    }

    fn check(&self, name: &str, median: [f32; 3], most: [f32; 3]) {
        let [m, p, w] = [50, 95, 100].map(|percent| self.at(percent));
        println!("{name}: median {m:.4?}, 95 % {p:.4?}, worst {w:.4?}");
        let within = |e: [f32; 3], limit: [f32; 3]| e.iter().zip(limit).all(|(e, l)| *e <= l);
        assert!(within(m, median) && within(p, most), "{name}: {m:?}, {p:?}");
    }
}

fn errors(m: &Match, to: (f64, f64), angle: f64, scale: f64) -> [f32; 3] {
    [
        (m.center_x - to.0 as f32)
            .abs()
            .max((m.center_y - to.1 as f32).abs()),
        (m.angle_deg - angle as f32).abs(),
        (m.scale - scale as f32).abs(),
    ]
}

fn best<P: Pixel>(
    template: Vec<P>,
    size: (usize, usize),
    image: &[P],
    compile: &CompileConfig,
    cfg: MatchConfig,
) -> Match {
    let template = Template::new(template, size.0, size.1).unwrap();
    let view = ImageView::from_slice(image, SIZE, SIZE).unwrap();
    Matcher::new(template.compile(compile).unwrap(), cfg)
        .unwrap()
        .best_match(view)
        .unwrap()
        .expect("a match")
}

fn middle((width, height): (usize, usize)) -> (f64, f64) {
    ((width - 1) as f64 / 2.0, (height - 1) as f64 / 2.0)
}

/// Random pose near the middle of the image.
fn place(rng: &mut Rng, turned: bool, scaled: bool) -> ((f64, f64), f64, f64) {
    let mut unit = || f64::from(rng.unit());
    let to = (79.0 + unit(), 79.0 + unit());
    let angle = if turned { 40.0 * unit() - 20.0 } else { 0.0 };
    let scale = if scaled { 0.8 + 0.4 * unit() } else { 1.0 };
    (to, angle, scale)
}

/// Position, then position and angle, then all three.
fn check(condition: Condition, median: [f32; 3], most: [f32; 3]) {
    for (turned, scaled) in [(false, false), (true, false), (true, true)] {
        let mut all = Vec::new();
        for (family, scene) in [waves, shapes].into_iter().enumerate() {
            for trial in 0..24u64 {
                let field = scene(100 * family as u64 + trial);
                let side = [32, 64, 96][trial as usize % 3];
                let size = (side, side);
                let mut rng = Rng::new(500 + trial);
                let (to, angle, scale) = place(&mut rng, turned, scaled);
                let template = quantize(&observe(&field, size, middle(size), 0.0, 1.0), 0.0, 0);
                let mut image = observe(&field, (SIZE, SIZE), to, angle, scale);
                for (i, v) in image.iter_mut().enumerate() {
                    let x = ((i % SIZE) as f64 - to.0) as f32 / side as f32;
                    let y = ((i / SIZE) as f64 - to.1) as f32 / side as f32;
                    match condition {
                        Condition::Noise => {}
                        Condition::Lighting => *v = 0.8 * *v + 25.0 + 30.0 * x,
                        Condition::Hidden if x > 0.12 && y > 0.12 => *v = 60.0,
                        Condition::Hidden => {}
                    }
                }
                let image = quantize(&image, NOISE, trial);
                let mut compile = CompileConfig::default();
                if turned {
                    compile = compile.with_rotation(RotationSearch::between(-25.0, 25.0));
                }
                if scaled {
                    compile = compile.with_scale(ScaleSearch::between(0.75, 1.25));
                }
                let m = best(template, size, &image, &compile, MatchConfig::default());
                all.push(errors(&m, to, angle, scale));
            }
        }
        let name = format!("{condition:?}, turned {turned}, scaled {scaled}");
        Errors::collect(all).check(&name, median, most);
    }
}

#[test]
fn poses_are_exact_with_noise() {
    check(
        Condition::Noise,
        [0.015, 0.025, 0.0005],
        [0.07, 0.25, 0.005],
    );
}

#[test]
fn a_lighting_gradient_does_not_move_the_match() {
    check(
        Condition::Lighting,
        [0.02, 0.03, 0.0006],
        [0.08, 0.35, 0.006],
    );
}

/// Only the median counts: some hidden objects are not found at all.
#[test]
fn a_hidden_corner_does_not_move_the_match() {
    check(Condition::Hidden, [0.025, 0.04, 0.0008], [f32::INFINITY; 3]);
}

/// The same scene in every pixel type and with both metrics.
#[test]
fn pixel_types_and_metrics_are_equally_exact() {
    fn run<P: Pixel>(name: &str, metric: Metric, convert: impl Fn(f32) -> P) {
        let size = (48, 48);
        let compile = CompileConfig::default().with_rotation(RotationSearch::between(-25.0, 25.0));
        let trials = (0..20u64).map(|trial| {
            let field = waves(trial);
            let mut rng = Rng::new(trial);
            let (to, angle, scale) = place(&mut rng, true, false);
            let template = observe(&field, size, middle(size), 0.0, 1.0);
            let image = observe(&field, (SIZE, SIZE), to, angle, scale);
            let mut noise = Rng::new(900 + trial);
            let image: Vec<P> = image
                .into_iter()
                .map(|v| convert(v + NOISE * noise.normal()))
                .collect();
            let template = template.into_iter().map(&convert).collect();
            let cfg = MatchConfig::default().with_metric(metric);
            errors(
                &best(template, size, &image, &compile, cfg),
                to,
                angle,
                scale,
            )
        });
        Errors::collect(trials).check(name, [0.02, 0.04, 0.0], [0.05, 0.15, 0.0]);
    }
    for metric in [Metric::Zncc, Metric::Ssd] {
        run("u8", metric, |v| v.round().clamp(0.0, 255.0) as u8);
        run("u16", metric, |v| {
            (v * 250.0).round().clamp(0.0, 65535.0) as u16
        });
        run("f32", metric, |v| v / 255.0);
    }
    run("f32, large offset", Metric::Zncc, |v| v + 1e5);
}

/// The ends of a long template move far when it turns.
#[test]
fn long_templates_settle_on_the_right_angle() {
    let size = (100, 20);
    let compile = CompileConfig::default().with_rotation(RotationSearch::default());
    let trials = (0..24u64).map(|trial| {
        let field = if trial % 2 == 0 {
            waves(trial)
        } else {
            shapes(trial)
        };
        let mut rng = Rng::new(trial);
        let to = (79.0 + f64::from(rng.unit()), 79.0 + f64::from(rng.unit()));
        let angle = 340.0 * f64::from(rng.unit()) - 170.0;
        let template = quantize(&observe(&field, size, middle(size), 0.0, 1.0), 0.0, 0);
        let image = quantize(&observe(&field, (SIZE, SIZE), to, angle, 1.0), NOISE, trial);
        let m = best(template, size, &image, &compile, MatchConfig::default());
        errors(&m, to, angle, 1.0)
    });
    let errors = Errors::collect(trials);
    errors.check("100x20", [0.02, 0.03, 0.0], [0.1, 0.15, 0.0]);
    assert!(errors.at(100)[1] < 0.3);
}

/// Stripes do not determine the position along them. The noise must not either.
#[test]
fn undetermined_directions_stay_at_the_start() {
    let size = (48, 48);
    let stripes: Field = Box::new(|_, y| 128.0 + 60.0 * (0.15 * y).sin());
    let template = quantize(&observe(&stripes, size, middle(size), 0.0, 1.0), 0.0, 0);
    for trial in 0..10 {
        let to = (79.5, 79.3);
        let image = quantize(&observe(&stripes, (SIZE, SIZE), to, 0.0, 1.0), NOISE, trial);
        // Only one column fits.
        let cfg = MatchConfig::default().with_region(Region::new(56, 45, 48, 70));
        let compile = CompileConfig::default();
        let m = best(template.clone(), size, &image, &compile, cfg);
        assert!((m.center_x - 79.5).abs() < 0.05, "{m:?}");
        assert!((m.center_y - 79.3).abs() < 0.05, "{m:?}");
    }
}

/// Noise in the template must not pull the match towards the places where
/// interpolation smooths it, halfway between pixels.
#[test]
fn a_noisy_template_of_low_contrast_does_not_attract_half_pixels() {
    let size = (64, 64);
    let mut pull = 0.0;
    let mut count = 0.0;
    for trial in 0..40u64 {
        let field = waves(trial);
        let faint = |image: Vec<f32>, seed| {
            let image: Vec<f32> = image.iter().map(|v| 128.0 + 0.1 * (v - 128.0)).collect();
            quantize(&image, 1.0, seed)
        };
        let template = faint(observe(&field, size, middle(size), 0.0, 1.0), 2 * trial);
        for quarter in [-0.25, 0.25] {
            let to = (79.5 + quarter, 79.5 - quarter);
            let image = observe(&field, (SIZE, SIZE), to, 0.0, 1.0);
            let image = faint(image, 2 * trial + 1);
            let compile = CompileConfig::default();
            let m = best(
                template.clone(),
                size,
                &image,
                &compile,
                MatchConfig::default(),
            );
            // The template's centre is at half a pixel, so 0.25 is halfway there.
            let sign = quarter.signum() as f32;
            pull += sign * (m.center_x - to.0 as f32) - sign * (m.center_y - to.1 as f32);
            count += 2.0;
        }
    }
    let pull = pull / count;
    println!("pull towards half pixels: {pull:.4}");
    assert!(pull.abs() < 0.01, "{pull}");
}

/// The object lies half a pixel outside, or the noise leads along a stripe.
#[test]
fn matches_stay_inside_the_region() {
    let size = (48, 48);
    let stripes: Field = Box::new(|_, y| 128.0 + 60.0 * (0.15 * y).sin());
    for trial in 0..20 {
        let template = quantize(
            &observe(&stripes, size, middle(size), 0.0, 1.0),
            NOISE,
            100 + trial,
        );
        let image = quantize(
            &observe(&stripes, (SIZE, SIZE), (79.5, 79.3), 0.0, 1.0),
            NOISE,
            trial,
        );
        for region in [Region::new(56, 45, 48, 70), Region::new(56, 30, 48, 73)] {
            let cfg = MatchConfig::default().with_region(region);
            let m = best(
                template.clone(),
                size,
                &image,
                &CompileConfig::default(),
                cfg,
            );
            assert_eq!(m.x, 56.0, "{m:?}");
            let last = (region.y + region.height - size.1) as f32;
            assert!(m.y >= region.y as f32 && m.y <= last, "{m:?}");
        }
    }
}

#[test]
fn the_fit_can_be_disabled() {
    let size = (64, 64);
    let compile = CompileConfig::default().with_rotation(RotationSearch::between(-25.0, 25.0));
    for trial in 0..10 {
        let field = waves(trial);
        let (to, angle, _) = place(&mut Rng::new(trial), true, false);
        let template = quantize(&observe(&field, size, middle(size), 0.0, 1.0), NOISE, 50);
        let image = observe(&field, (SIZE, SIZE), to, angle, 1.0);
        let image = quantize(&image, NOISE, trial);
        let run = |cfg| best(template.clone(), size, &image, &compile, cfg);
        let fitted = run(MatchConfig::default());
        let quick = run(MatchConfig::default().with_least_squares(false));
        assert_eq!(fitted.score, quick.score);
        assert_ne!(fitted, quick);
        assert!(errors(&quick, to, angle, 1.0)[0] < 0.6, "{quick:?}");
    }
}
