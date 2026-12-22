//! Angle helpers.

/// Wraps an angle in degrees to the range [-180, 180).
pub(crate) fn wrap_deg(angle_deg: f32) -> f32 {
    if (-180.0..180.0).contains(&angle_deg) {
        return angle_deg;
    }
    let wrapped = (angle_deg + 180.0).rem_euclid(360.0) - 180.0;
    // `rem_euclid` can round up to the modulus itself.
    if wrapped >= 180.0 {
        -180.0
    } else {
        wrapped
    }
}

#[cfg(test)]
mod tests {
    use super::wrap_deg;

    #[test]
    fn wrap_deg_maps_to_expected_range() {
        assert_eq!(wrap_deg(181.0), -179.0);
        assert_eq!(wrap_deg(-181.0), 179.0);
        assert_eq!(wrap_deg(540.0), -180.0);
        assert_eq!(wrap_deg(180.0), -180.0);
        assert_eq!(wrap_deg(-180.0), -180.0);
        assert!(wrap_deg(-180.000_01) < 180.0);
    }
}
