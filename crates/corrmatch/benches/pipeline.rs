//! End-to-end and building-block benchmarks on realistic scenes.
//!
//! Benchmark names are stable across versions so that
//! `cargo bench --bench pipeline -- --baseline <name>` stays meaningful.

#[path = "../tests/common/mod.rs"]
mod common;

use common::{crop, quantize, render, Scene};
use corrmatch::{
    CompileConfig, CompileConfigNoRot, CompiledTemplate, ImageView, MatchConfig, Matcher, Metric,
    RotationMode, Template,
};
use criterion::{criterion_group, criterion_main, Criterion};
use std::hint::black_box;
use std::time::Duration;

struct Fixture {
    image: Vec<u8>,
    width: usize,
    height: usize,
}

impl Fixture {
    fn new(width: usize, height: usize) -> Self {
        let scene = render(Scene::Natural, width, height, 11);
        Self {
            image: quantize(&scene, 3.0, 12),
            width,
            height,
        }
    }

    fn view(&self) -> ImageView<'_, u8> {
        ImageView::from_slice(&self.image, self.width, self.height).unwrap()
    }

    fn template(&self, side: usize) -> Template {
        let (x, y) = (self.width / 2 + 13, self.height / 3 + 7);
        Template::new(crop(&self.image, self.width, x, y, side, side), side, side).unwrap()
    }
}

fn translation(template: &Template, metric: Metric, parallel: bool) -> Matcher {
    let compiled =
        CompiledTemplate::compile_unrotated(template, CompileConfigNoRot::default()).unwrap();
    let mut cfg = MatchConfig::default();
    cfg.metric = metric;
    cfg.parallel = parallel;
    Matcher::new(compiled).with_config(cfg)
}

fn rotation(template: &Template, metric: Metric, parallel: bool) -> Matcher {
    let compiled = CompiledTemplate::compile_rotated(template, CompileConfig::default()).unwrap();
    let mut cfg = MatchConfig::default();
    cfg.metric = metric;
    cfg.rotation = RotationMode::Enabled;
    cfg.parallel = parallel;
    Matcher::new(compiled).with_config(cfg)
}

/// Rotation compile and one search, i.e. the cost before any plan is cached.
fn compile_rotation(template: &Template) -> CompiledTemplate {
    CompiledTemplate::compile_rotated(template, CompileConfig::default()).unwrap()
}

fn benches(c: &mut Criterion) {
    let large = Fixture::new(1280, 1024);
    let small = Fixture::new(640, 480);

    let mut run = |name: &str, fixture: &Fixture, matcher: &Matcher| {
        c.bench_function(name, |b| {
            b.iter(|| black_box(matcher.match_image(black_box(fixture.view())).unwrap()));
        });
    };
    for side in [64, 128, 256] {
        let template = large.template(side);
        run(
            &format!("translation/zncc/{side}"),
            &large,
            &translation(&template, Metric::Zncc, false),
        );
    }
    let template = large.template(128);
    run(
        "translation/ssd/128",
        &large,
        &translation(&template, Metric::Ssd, false),
    );
    run(
        "translation/zncc_parallel/128",
        &large,
        &translation(&template, Metric::Zncc, true),
    );
    for side in [64, 128] {
        let template = small.template(side);
        run(
            &format!("rotation/zncc/{side}"),
            &small,
            &rotation(&template, Metric::Zncc, false),
        );
    }
    let template = small.template(128);
    run(
        "rotation/ssd/128",
        &small,
        &rotation(&template, Metric::Ssd, false),
    );
    run(
        "rotation/zncc_parallel/128",
        &small,
        &rotation(&template, Metric::Zncc, true),
    );
    c.bench_function("compile/rotation/128", |b| {
        b.iter(|| black_box(compile_rotation(black_box(&template))));
    });
}

criterion_group! {
    name = pipeline;
    config = Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));
    targets = benches
}
criterion_main!(pipeline);
