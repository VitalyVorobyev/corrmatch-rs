//! End-to-end and building-block benchmarks on realistic scenes.
//!
//! Benchmark names are stable across versions so that
//! `cargo bench --bench pipeline -- --baseline <name>` stays meaningful.

#[path = "../tests/common/mod.rs"]
mod common;

use common::{crop, quantize, render, transform, Scene};
use corrmatch::{
    CompileConfig, CompiledTemplate, ImageView, MatchConfig, Matcher, Metric, RotationSearch,
    ScaleSearch, Template,
};
use criterion::{criterion_group, criterion_main, Criterion};
use std::hint::black_box;
use std::time::Duration;

struct Fixture {
    image: Vec<u8>,
    /// A second exposure with other noise, shifted by a fraction of a pixel. The
    /// templates come from here, so that they never fit the image exactly.
    reference: Vec<u8>,
    width: usize,
    height: usize,
}

impl Fixture {
    fn new(width: usize, height: usize) -> Self {
        let scene = render(Scene::Natural, width, height, 11);
        let shifted = transform(&scene, width, height, (0.0, 0.0), (0.4, 0.3), 0.0, 1.0);
        Self {
            image: quantize(&scene, 3.0, 12),
            reference: quantize(&shifted, 3.0, 13),
            width,
            height,
        }
    }

    fn view(&self) -> ImageView<'_, u8> {
        ImageView::from_slice(&self.image, self.width, self.height).unwrap()
    }

    fn template(&self, side: usize) -> Template {
        let (x, y) = (self.width / 2 + 13, self.height / 3 + 7);
        Template::new(
            crop(&self.reference, self.width, x, y, side, side),
            side,
            side,
        )
        .unwrap()
    }
}

fn matcher(compiled: CompiledTemplate, metric: Metric, parallel: bool) -> Matcher {
    let cfg = MatchConfig::default()
        .with_metric(metric)
        .with_parallel(parallel);
    Matcher::new(compiled, cfg).unwrap()
}

fn translation(template: &Template, metric: Metric, parallel: bool) -> Matcher {
    let compiled = template.compile(&CompileConfig::default()).unwrap();
    matcher(compiled, metric, parallel)
}

fn rotation(template: &Template, metric: Metric, parallel: bool) -> Matcher {
    matcher(compile_rotation(template), metric, parallel)
}

fn compile_rotation(template: &Template) -> CompiledTemplate {
    let cfg = CompileConfig::default().with_rotation(RotationSearch::default());
    template.compile(&cfg).unwrap()
}

fn rotation_and_scale(template: &Template) -> Matcher {
    let cfg = CompileConfig::default()
        .with_rotation(RotationSearch::between(-20.0, 20.0))
        .with_scale(ScaleSearch::between(0.8, 1.2));
    matcher(template.compile(&cfg).unwrap(), Metric::Zncc, false)
}

fn benches(c: &mut Criterion) {
    let large = Fixture::new(1280, 1024);
    let small = Fixture::new(640, 480);

    let mut run = |name: &str, fixture: &Fixture, matcher: &Matcher| {
        c.bench_function(name, |b| {
            b.iter(|| black_box(matcher.best_match(black_box(fixture.view())).unwrap()));
        });
    };
    for side in [32, 64, 128, 256] {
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
    for side in [32, 64, 128] {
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
    run(
        "rotation_scale/zncc/128",
        &small,
        &rotation_and_scale(&template),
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
