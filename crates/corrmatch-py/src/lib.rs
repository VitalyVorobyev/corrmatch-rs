//! Native part of the `corrmatch` Python package.
//!
//! Configurations arrive as JSON written by the dataclasses in
//! `python/corrmatch/config.py`, so names, defaults and validation come from
//! the Rust types. The public Python API is in `python/corrmatch/__init__.py`.

use corrmatch::CompiledTemplate as Template;
use corrmatch::{CorrMatchError, CorrMatchResult, OwnedImage, Pixel};
use numpy::{Element, IntoPyArray, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use serde::de::DeserializeOwned;
use std::sync::Arc;

fn to_py_err(error: CorrMatchError) -> PyErr {
    match error {
        CorrMatchError::ImageIo { .. } => PyOSError::new_err(error.to_string()),
        _ => PyValueError::new_err(error.to_string()),
    }
}

fn parse<T: DeserializeOwned>(json: &str) -> PyResult<T> {
    serde_json::from_str(json).map_err(|e| PyValueError::new_err(format!("invalid config: {e}")))
}

/// One value for each supported pixel type.
enum Typed<A, B, C> {
    U8(A),
    U16(B),
    F32(C),
}

/// Runs the same expression for whichever pixel type is present.
macro_rules! each {
    ($typed:expr, $value:ident => $body:expr) => {
        match $typed {
            Typed::U8($value) => $body,
            Typed::U16($value) => $body,
            Typed::F32($value) => $body,
        }
    };
}

/// Like `each!`, wrapping the result for the same pixel type again.
macro_rules! map {
    ($typed:expr, $value:ident => $body:expr) => {
        match $typed {
            Typed::U8($value) => Typed::U8($body),
            Typed::U16($value) => Typed::U16($body),
            Typed::F32($value) => Typed::F32($body),
        }
    };
}

type Image = Typed<OwnedImage<u8>, OwnedImage<u16>, OwnedImage<f32>>;
type Compiled = Typed<Arc<Template<u8>>, Arc<Template<u16>>, Arc<Template<f32>>>;
type Matchers = Typed<corrmatch::Matcher<u8>, corrmatch::Matcher<u16>, corrmatch::Matcher<f32>>;

impl<A, B, C> Typed<A, B, C> {
    fn dtype(&self) -> &'static str {
        match self {
            Self::U8(_) => "uint8",
            Self::U16(_) => "uint16",
            Self::F32(_) => "float32",
        }
    }
}

/// Copies an array of any memory layout into row-major order.
///
/// Working on a copy allows releasing the GIL: other Python threads may write
/// to the array meanwhile. The copy takes a small fraction of the search time.
fn copy<P: Pixel + Element>(array: &Bound<'_, PyArray2<P>>) -> PyResult<OwnedImage<P>> {
    let (height, width) = (array.shape()[0], array.shape()[1]);
    let array = array.try_readonly()?;
    let pixels = match array.as_slice() {
        Ok(slice) if array.is_c_contiguous() => slice.to_vec(),
        _ => array.as_array().iter().copied().collect(),
    };
    OwnedImage::new(pixels, width, height).map_err(to_py_err)
}

fn image(object: &Bound<'_, PyAny>) -> PyResult<Image> {
    if let Ok(array) = object.cast::<PyArray2<u8>>() {
        Ok(Typed::U8(copy(array)?))
    } else if let Ok(array) = object.cast::<PyArray2<u16>>() {
        Ok(Typed::U16(copy(array)?))
    } else if let Ok(array) = object.cast::<PyArray2<f32>>() {
        Ok(Typed::F32(copy(array)?))
    } else {
        Err(PyTypeError::new_err(
            "expected a 2-D numpy array of dtype uint8, uint16 or float32",
        ))
    }
}

/// `(center_x, center_y, x, y, angle_deg, scale, score)`
type MatchFields = (f32, f32, f32, f32, f32, f32, f32);

/// A template prepared for matching.
#[pyclass(frozen)]
struct CompiledTemplate {
    inner: Compiled,
}

#[pymethods]
impl CompiledTemplate {
    #[new]
    fn new(py: Python<'_>, template: &Bound<'_, PyAny>, config: &str) -> PyResult<Self> {
        fn compile<P: Pixel>(
            image: &OwnedImage<P>,
            config: &corrmatch::CompileConfig,
        ) -> CorrMatchResult<Arc<Template<P>>> {
            let template = corrmatch::Template::from_view(image.view())?;
            template.compile(config).map(Arc::new)
        }
        let config = parse(config)?;
        let template = image(template)?;
        let inner = py
            .detach(|| {
                Ok(match &template {
                    Typed::U8(t) => Typed::U8(compile(t, &config)?),
                    Typed::U16(t) => Typed::U16(compile(t, &config)?),
                    Typed::F32(t) => Typed::F32(compile(t, &config)?),
                })
            })
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn width(&self) -> usize {
        each!(&self.inner, t => t.width())
    }

    #[getter]
    fn height(&self) -> usize {
        each!(&self.inner, t => t.height())
    }

    #[getter]
    fn num_levels(&self) -> usize {
        each!(&self.inner, t => t.num_levels())
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.dtype()
    }
}

/// Finds a compiled template in images.
#[pyclass(frozen)]
struct Matcher {
    inner: Matchers,
}

#[pymethods]
impl Matcher {
    #[new]
    fn new(template: &CompiledTemplate, config: &str) -> PyResult<Self> {
        let config: corrmatch::MatchConfig = parse(config)?;
        let inner = map!(&template.inner, t => {
            corrmatch::Matcher::new(Arc::clone(t), config).map_err(to_py_err)?
        });
        Ok(Self { inner })
    }

    fn top_matches(
        &self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        k: usize,
    ) -> PyResult<Vec<MatchFields>> {
        let image = self::image(image)?;
        let found = py.detach(|| match (&self.inner, &image) {
            (Typed::U8(m), Typed::U8(i)) => Some(m.top_matches(i.view(), k)),
            (Typed::U16(m), Typed::U16(i)) => Some(m.top_matches(i.view(), k)),
            (Typed::F32(m), Typed::F32(i)) => Some(m.top_matches(i.view(), k)),
            _ => None,
        });
        let found = found.ok_or_else(|| {
            PyTypeError::new_err(format!(
                "the image is {} but the template is {}",
                image.dtype(),
                self.inner.dtype()
            ))
        })?;
        Ok(found
            .map_err(to_py_err)?
            .iter()
            .map(|m| {
                (
                    m.center_x,
                    m.center_y,
                    m.x,
                    m.y,
                    m.angle_deg,
                    m.scale,
                    m.score,
                )
            })
            .collect())
    }
}

/// Raises `ValueError` if a compile configuration is invalid.
#[pyfunction]
fn validate_compile_config(config: &str) -> PyResult<()> {
    let config: corrmatch::CompileConfig = parse(config)?;
    config.validate().map_err(to_py_err)
}

/// Raises `ValueError` if a match configuration is invalid.
#[pyfunction]
fn validate_match_config(config: &str) -> PyResult<()> {
    let config: corrmatch::MatchConfig = parse(config)?;
    config.validate().map_err(to_py_err)
}

/// The library's default `(compile, match)` configurations as JSON.
#[pyfunction]
fn default_configs() -> PyResult<(String, String)> {
    let to_json_err = |e: serde_json::Error| PyValueError::new_err(e.to_string());
    Ok((
        serde_json::to_string(&corrmatch::CompileConfig::default()).map_err(to_json_err)?,
        serde_json::to_string(&corrmatch::MatchConfig::default()).map_err(to_json_err)?,
    ))
}

/// Rotates an image about its centre; returns the image and a 0/1 mask.
#[pyfunction]
fn rotate_bilinear_masked<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    angle_deg: f32,
    fill: f32,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray2<u8>>)> {
    fn rotate<'py, P: Pixel + Element>(
        py: Python<'py>,
        image: &OwnedImage<P>,
        angle_deg: f32,
        fill: P,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray2<u8>>)> {
        let shape = [image.height(), image.width()];
        let (rotated, mask) =
            corrmatch::lowlevel::rotate_bilinear_masked(image.view(), angle_deg, fill);
        let rotated = rotated.into_data().into_pyarray(py).reshape(shape)?;
        Ok((rotated.into_any(), mask.into_pyarray(py).reshape(shape)?))
    }
    match self::image(image)? {
        // Float to integer casts saturate.
        Typed::U8(i) => rotate(py, &i, angle_deg, fill.round() as u8),
        Typed::U16(i) => rotate(py, &i, angle_deg, fill.round() as u16),
        Typed::F32(i) => rotate(py, &i, angle_deg, fill),
    }
}

#[pymodule]
fn _corrmatch(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CompiledTemplate>()?;
    m.add_class::<Matcher>()?;
    m.add_function(wrap_pyfunction!(validate_compile_config, m)?)?;
    m.add_function(wrap_pyfunction!(validate_match_config, m)?)?;
    m.add_function(wrap_pyfunction!(default_configs, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_bilinear_masked, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))
}
