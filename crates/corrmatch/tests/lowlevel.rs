//! Masked rotation, scoring and scanning.

mod common;

use common::{quantize, render, Rng, Scene};
use corrmatch::lowlevel::{rotate_bilinear_masked, MaskedTemplate};
use corrmatch::{ImageView, Metric, OwnedImage};

fn scene(width: usize, height: usize) -> OwnedImage {
    let pixels = quantize(&render(Scene::Texture, width, height, 4), 0.0, 0);
    OwnedImage::new(pixels, width, height).unwrap()
}

#[test]
fn masked_template_finds_its_source() {
    let image = scene(96, 80);
    let patch = image.view().roi(37, 22, 24, 18).unwrap();
    let mut rng = Rng::new(3);
    let mask: Vec<u8> = (0..24 * 18).map(|_| u8::from(rng.below(3) > 0)).collect();
    let template = MaskedTemplate::new(patch, &mask).unwrap();
    let selected = mask.iter().filter(|&&m| m > 0).count();
    assert_eq!(template.num_pixels(), selected);

    for (metric, perfect) in [(Metric::Zncc, 1.0), (Metric::Ssd, 0.0)] {
        let peaks = template.scan(image.view(), metric, 5, 0.0);
        assert_eq!((peaks[0].x, peaks[0].y, peaks[0].score), (37, 22, perfect));
        assert!(peaks.windows(2).all(|p| p[0].score > p[1].score));
        for peak in peaks {
            let score = template.score_at(image.view(), metric, peak.x, peak.y, 0.0);
            assert_eq!(score, Some(peak.score));
        }
    }
}

#[test]
fn positions_refer_to_the_unmasked_corner() {
    let image = scene(64, 64);
    let patch = image.view().roi(20, 30, 16, 16).unwrap();
    // Only the lower right quarter counts.
    let mask: Vec<u8> = (0..256)
        .map(|i| u8::from(i % 16 >= 8 && i / 16 >= 8))
        .collect();
    let template = MaskedTemplate::new(patch, &mask).unwrap();
    let best = template.scan(image.view(), Metric::Zncc, 1, 0.0)[0];
    assert_eq!((best.x, best.y), (20, 30));
    let score = |x, y| template.score_at(image.view(), Metric::Zncc, x, y, 0.0);
    assert!(score(48, 48).is_some());
    assert!(score(49, 48).is_none());
}

#[test]
fn large_bright_templates_do_not_overflow() {
    // The sums exceed 32 bits.
    let image = OwnedImage::new(
        (0..700 * 700)
            .map(|i| 250 + ((i % 700) / 9 + (i / 700) / 7) as u8 % 6)
            .collect(),
        700,
        700,
    )
    .unwrap();
    let patch = image.view().roi(30, 41, 600, 600).unwrap();
    let template = MaskedTemplate::new(patch, &[1; 360_000]).unwrap();
    let score = template.score_at(image.view(), Metric::Zncc, 30, 41, 0.0);
    assert_eq!(score, Some(1.0));
}

#[test]
fn bad_masks_and_small_images_are_handled() {
    let image = scene(16, 16);
    let patch = image.view().roi(0, 0, 8, 8).unwrap();
    assert!(MaskedTemplate::new(patch, &[1; 63]).is_err());
    assert!(MaskedTemplate::new(patch, &[0; 64]).is_err());
    let template = MaskedTemplate::new(image.view(), &[1; 256]).unwrap();
    assert!(template.scan(patch, Metric::Zncc, 3, 0.0).is_empty());
    assert_eq!(template.score_at(patch, Metric::Zncc, 0, 0, 0.0), None);
}

#[test]
fn flat_windows_have_no_zncc_score() {
    let flat = [9u8; 256];
    let image = ImageView::from_slice(&flat, 16, 16).unwrap();
    let patch: Vec<u8> = (0..16).collect();
    let patch = ImageView::from_slice(&patch, 4, 4).unwrap();
    let template = MaskedTemplate::new(patch, &[1; 16]).unwrap();
    assert!(template.scan(image, Metric::Zncc, 3, 0.0).is_empty());
    assert!(template.score_at(image, Metric::Ssd, 2, 2, 0.0).is_some());
}

#[test]
fn rotation_follows_the_angle_convention() {
    let image = scene(9, 9);
    let (same, mask) = rotate_bilinear_masked(image.view(), 0.0, 0);
    assert_eq!(same, image);
    assert!(mask.iter().all(|&m| m == 1));

    let (turned, mask) = rotate_bilinear_masked(image.view(), 90.0, 0);
    assert!(mask.iter().all(|&m| m == 1));
    let (from, to) = (image.view(), turned.view());
    for y in 0..9 {
        for x in 0..9 {
            // +x turns towards +y.
            assert_eq!(from.get(x, y), to.get(8 - y, x));
        }
    }
    let (_, mask) = rotate_bilinear_masked(image.view(), 45.0, 7);
    assert_eq!((mask[0], mask[40]), (0, 1));
}
