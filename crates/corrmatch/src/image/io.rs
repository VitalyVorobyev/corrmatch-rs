//! Convenience helpers for loading images via the `image` crate.
//!
//! Available when the `image-io` feature is enabled.

use crate::image::{ImageView, OwnedImage};
use crate::util::{CorrMatchError, CorrMatchResult};
use std::path::Path;

/// Creates a borrowed view from a grayscale image buffer.
pub fn view_from_gray_image(img: &image::GrayImage) -> CorrMatchResult<ImageView<'_, u8>> {
    let width = img.width() as usize;
    let height = img.height() as usize;
    ImageView::from_slice(img.as_raw(), width, height)
}

/// Creates an owned image from a grayscale image buffer.
pub fn owned_from_gray_image(img: &image::GrayImage) -> CorrMatchResult<OwnedImage> {
    let width = img.width() as usize;
    let height = img.height() as usize;
    OwnedImage::new(img.as_raw().clone(), width, height)
}

/// Creates an owned grayscale image from a dynamic image.
pub fn owned_from_dynamic_image(img: &image::DynamicImage) -> CorrMatchResult<OwnedImage> {
    let gray = img.to_luma8();
    owned_from_gray_image(&gray)
}

/// Loads an image from disk and converts it to a grayscale owned image.
pub fn load_gray_image<P: AsRef<Path>>(path: P) -> CorrMatchResult<OwnedImage> {
    let img = image::open(path).map_err(|err| CorrMatchError::ImageIo {
        reason: err.to_string(),
    })?;
    owned_from_dynamic_image(&img)
}

/// Loads an image from disk and converts it to 16-bit grayscale.
///
/// Images with 8 bits per channel are scaled by 257, so white is 65535 for both.
pub fn load_gray16_image<P: AsRef<Path>>(path: P) -> CorrMatchResult<OwnedImage<u16>> {
    let img = image::open(path).map_err(|err| CorrMatchError::ImageIo {
        reason: err.to_string(),
    })?;
    let gray = img.into_luma16();
    let (width, height) = (gray.width() as usize, gray.height() as usize);
    OwnedImage::new(gray.into_raw(), width, height)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_load_with_either_depth() {
        let path = std::env::temp_dir().join(format!("corrmatch-io-{}.png", std::process::id()));
        let pixels = image::ImageBuffer::<image::Luma<u16>, _>::from_raw(2, 1, vec![257u16, 65535]);
        pixels.unwrap().save(&path).unwrap();
        let deep = load_gray16_image(&path);
        let shallow = load_gray_image(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(deep.unwrap().data(), [257, 65535]);
        assert_eq!(shallow.unwrap().data(), [1, 255]);
        assert!(load_gray16_image(&path).is_err());
    }
}
