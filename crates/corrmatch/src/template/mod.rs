//! Template storage and rendering.

use crate::bank::CompiledTemplate;
use crate::config::CompileConfig;
use crate::image::{ImageView, OwnedImage};
use crate::pixel::Pixel;
use crate::util::{CorrMatchError, CorrMatchResult};

pub(crate) mod plan;
pub(crate) mod rotate;
pub(crate) mod sampler;

/// Owned template image.
///
/// [`compile`](Self::compile) it before matching.
#[derive(Clone, Debug, PartialEq)]
pub struct Template<P = u8> {
    img: OwnedImage<P>,
}

impl<P: Pixel> Template<P> {
    /// Creates a template from a contiguous row-major buffer.
    pub fn new(data: Vec<P>, width: usize, height: usize) -> CorrMatchResult<Self> {
        Self::from_image(OwnedImage::new(data, width, height)?)
    }

    /// Creates a template by copying a view, for example a region of an image.
    pub fn from_view(view: ImageView<'_, P>) -> CorrMatchResult<Self> {
        Self::from_image(OwnedImage::from_view(view))
    }

    fn from_image(img: OwnedImage<P>) -> CorrMatchResult<Self> {
        if !img.view().is_finite() {
            return Err(CorrMatchError::NonFinitePixel);
        }
        Ok(Self { img })
    }

    /// Prepares the template for matching; see [`CompiledTemplate::new`].
    pub fn compile(&self, cfg: &CompileConfig) -> CorrMatchResult<CompiledTemplate<P>> {
        CompiledTemplate::new(self, cfg)
    }

    /// Returns the template width.
    pub fn width(&self) -> usize {
        self.img.width()
    }

    /// Returns the template height.
    pub fn height(&self) -> usize {
        self.img.height()
    }

    /// Returns a borrowed view of the template data.
    pub fn view(&self) -> ImageView<'_, P> {
        self.img.view()
    }
}
