//! Construction and validation of views, images, templates and compiled templates.

use corrmatch::{
    CompileConfig, CompiledTemplate, CorrMatchError, ImageView, MatchConfig, Matcher, OwnedImage,
    RotationSearch, ScaleSearch, Template,
};

/// Matchers and templates are shared between threads.
#[test]
fn matchers_and_templates_are_send_and_sync() {
    fn check<T: Send + Sync>() {}
    check::<Matcher<u8>>();
    check::<Matcher<u16>>();
    check::<Matcher<f32>>();
    check::<CompiledTemplate>();
}

#[test]
fn views_reject_inconsistent_dimensions() {
    let data = [0u8; 8];
    let invalid = |width, height| CorrMatchError::InvalidDimensions { width, height };
    assert_eq!(
        ImageView::from_slice(&data, 0, 1).unwrap_err(),
        invalid(0, 1)
    );
    assert_eq!(
        ImageView::from_slice(&data, 1, 0).unwrap_err(),
        invalid(1, 0)
    );
    assert_eq!(
        ImageView::new(&data, 4, 1, 3).unwrap_err(),
        CorrMatchError::InvalidStride {
            width: 4,
            stride: 3
        }
    );
    assert_eq!(
        ImageView::new(&data[..3], 2, 2, 2).unwrap_err(),
        CorrMatchError::BufferTooSmall { needed: 4, got: 3 }
    );
    // The last row does not need padding.
    assert!(ImageView::new(&data[..7], 3, 2, 4).is_ok());
    assert!(ImageView::new(&data, usize::MAX, 2, usize::MAX).is_err());
}

#[test]
fn regions_share_the_parent_buffer() {
    let data: Vec<u8> = (0..16).collect();
    let view = ImageView::from_slice(&data, 4, 4).unwrap();
    let roi = view.roi(1, 1, 2, 2).unwrap();
    assert_eq!((roi.width(), roi.height(), roi.stride()), (2, 2, 4));
    assert_eq!(roi.row(0).unwrap(), [5, 6]);
    assert_eq!(roi.row(1).unwrap(), [9, 10]);
    assert_eq!(roi.get(0, 0), Some(&5));
    assert_eq!(roi.get(2, 0), None);
    assert_eq!(OwnedImage::from_view(roi).data(), [5, 6, 9, 10]);
    assert_eq!(
        view.roi(3, 3, 2, 2).unwrap_err(),
        CorrMatchError::RoiOutOfBounds {
            x: 3,
            y: 3,
            width: 2,
            height: 2,
            img_width: 4,
            img_height: 4,
        }
    );
    assert!(view.roi(usize::MAX, 0, 2, 2).is_err());
}

#[test]
fn owned_buffers_must_match_their_size() {
    assert!(OwnedImage::new(vec![0u16; 6], 3, 2).is_ok());
    assert!(matches!(
        OwnedImage::new(vec![0u16; 5], 3, 2),
        Err(CorrMatchError::BufferTooSmall { .. })
    ));
    assert!(matches!(
        Template::new(vec![0u16; 7], 3, 2),
        Err(CorrMatchError::BufferTooLarge { .. })
    ));
}

#[test]
fn unusable_templates_are_rejected() {
    let flat = Template::new(vec![5u8; 400], 20, 20).unwrap();
    assert!(matches!(
        flat.compile(&CompileConfig::default()),
        Err(CorrMatchError::DegenerateTemplate { .. })
    ));
    assert_eq!(
        Template::new(vec![0.0, f32::NAN], 2, 1).unwrap_err(),
        CorrMatchError::NonFinitePixel
    );
}

#[test]
fn pyramid_depth_follows_the_shorter_side() {
    let template = |width: usize, height: usize| {
        let data = (0..width * height)
            .map(|i| ((i % width) / 16 * 40 + (i / width) / 16 * 25) as u8)
            .collect();
        Template::new(data, width, height).unwrap()
    };
    let levels = |t: &Template, cfg: CompileConfig| t.compile(&cfg).unwrap().num_levels();
    let default = CompileConfig::default;
    assert_eq!(levels(&template(96, 96), default()), 4);
    assert_eq!(levels(&template(96, 32), default()), 2);
    assert_eq!(levels(&template(32, 23), default()), 1);
    assert_eq!(levels(&template(96, 96), default().with_max_levels(2)), 2);
    // At half the size there is one level less.
    let halved = default().with_scale(ScaleSearch::between(0.5, 1.0));
    assert_eq!(levels(&template(96, 96), halved), 3);
}

#[test]
fn fine_patterns_end_the_pyramid_early() {
    let checkerboard = (0..64 * 64)
        .map(|i| if (i / 64 + i % 64) % 2 == 0 { 20 } else { 220 })
        .collect();
    let template = Template::<u8>::new(checkerboard, 64, 64).unwrap();
    let compiled = template.compile(&CompileConfig::default()).unwrap();
    assert_eq!(compiled.num_levels(), 1);
}

#[test]
fn invalid_configurations_are_reported_early() {
    let template = Template::new((0..=255u8).collect(), 16, 16).unwrap();
    let rotation = RotationSearch::default().with_min_step_deg(-1.0);
    assert!(matches!(
        template.compile(&CompileConfig::default().with_rotation(rotation)),
        Err(CorrMatchError::InvalidConfig { .. })
    ));
    let too_fine = RotationSearch::default().with_min_step_deg(1e-5);
    assert!(matches!(
        template
            .compile(&CompileConfig::default().with_rotation(too_fine.with_coarse_step_deg(1e-5))),
        Err(CorrMatchError::InvalidConfig { .. })
    ));
    let compiled = template.compile(&CompileConfig::default()).unwrap();
    assert!(matches!(
        Matcher::new(compiled, MatchConfig::default().with_beam_width(0)),
        Err(CorrMatchError::InvalidConfig { .. })
    ));
}
