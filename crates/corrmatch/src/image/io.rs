//! Loading images from files.

use crate::image::OwnedImage;
use crate::util::{CorrMatchError, CorrMatchResult};
use std::path::Path;

fn open(path: &Path) -> CorrMatchResult<image::DynamicImage> {
    image::open(path).map_err(|err| CorrMatchError::ImageIo {
        reason: err.to_string(),
    })
}

/// Loads an image from disk and converts it to 8-bit grayscale.
pub fn load_gray_image<P: AsRef<Path>>(path: P) -> CorrMatchResult<OwnedImage> {
    let gray = open(path.as_ref())?.into_luma8();
    let (width, height) = (gray.width() as usize, gray.height() as usize);
    OwnedImage::new(gray.into_raw(), width, height)
}

/// Loads an image from disk and converts it to 16-bit grayscale.
///
/// Images with 8 bits per channel are scaled by 257, so white is 65535 for both.
pub fn load_gray16_image<P: AsRef<Path>>(path: P) -> CorrMatchResult<OwnedImage<u16>> {
    let gray = open(path.as_ref())?.into_luma16();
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
