//! Sub-sample peak localization.

/// Peak offset, in `[-1, 1]`, of the parabola through three samples at
/// `-1, 0, 1`.
///
/// Returns 0 if a sample is missing (not finite) or the samples do not bracket
/// a maximum.
pub(crate) fn peak_offset(before: f32, centre: f32, after: f32) -> f32 {
    let curvature = before - 2.0 * centre + after;
    if !curvature.is_finite() || curvature >= 0.0 {
        return 0.0;
    }
    let offset = 0.5 * (before - after) / curvature;
    if offset.abs() <= 1.0 {
        offset
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::peak_offset;

    #[test]
    fn recovers_a_parabola() {
        for peak in [-0.4f32, 0.0, 0.25] {
            let f = |x: f32| 1.0 - (x - peak).powi(2);
            assert!((peak_offset(f(-1.0), f(0.0), f(1.0)) - peak).abs() < 1e-5);
        }
    }

    #[test]
    fn falls_back_to_the_centre() {
        assert_eq!(peak_offset(1.0, 0.5, 1.0), 0.0);
        assert_eq!(peak_offset(1.0, 1.0, 1.0), 0.0);
        assert_eq!(peak_offset(f32::NEG_INFINITY, 0.5, 0.4), 0.0);
    }
}
