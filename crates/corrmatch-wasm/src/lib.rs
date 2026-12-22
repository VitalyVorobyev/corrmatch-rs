//! WebAssembly bindings for the corrmatch template matching library.
//!
//! Three functions are exported to JavaScript: [`default_config_json`],
//! [`match_template_json`] and [`match_region_json`]. Images are 8-bit
//! grayscale, row-major, one byte per pixel. Configuration and results are
//! JSON strings; see the README for the shapes and the coordinate convention.
//!
//! The logic lives in [`request`] as plain Rust functions, so it is tested
//! natively; the functions here only convert errors into JavaScript `Error`s.

pub mod request;

use wasm_bindgen::prelude::*;

fn js_error(message: String) -> JsValue {
    js_sys::Error::new(&message).into()
}

/// The default request configuration as a JSON string:
/// `{"compile": {...}, "match": {...}, "top_k": 1}`.
///
/// The shape is described by `schemas/match_request_config.json`, which ships
/// inside the npm package.
#[wasm_bindgen]
pub fn default_config_json() -> Result<String, JsValue> {
    request::default_config_json().map_err(js_error)
}

/// Finds `template` in `image` and returns the matches as a JSON string.
///
/// Missing config fields take their defaults; unknown fields are rejected.
#[wasm_bindgen]
pub fn match_template_json(
    image: &[u8],
    width: u32,
    height: u32,
    template: &[u8],
    template_width: u32,
    template_height: u32,
    config_json: &str,
) -> Result<String, JsValue> {
    request::match_template(
        image,
        width as usize,
        height as usize,
        template,
        template_width as usize,
        template_height as usize,
        config_json,
    )
    .map_err(js_error)
}

/// Like [`match_template_json`], with the template cut from an integer pixel
/// region of `image`. A region that is not made of non-negative integers, is
/// empty, or does not lie fully inside the image is rejected.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn match_region_json(
    image: &[u8],
    width: u32,
    height: u32,
    region_x: f64,
    region_y: f64,
    region_w: f64,
    region_h: f64,
    config_json: &str,
) -> Result<String, JsValue> {
    request::match_region(
        image,
        width as usize,
        height as usize,
        [region_x, region_y, region_w, region_h],
        config_json,
    )
    .map_err(js_error)
}
