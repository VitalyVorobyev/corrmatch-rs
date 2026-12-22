//! Evenly spaced samples of an angle or scale range.

/// Evenly spaced samples, addressed by index.
///
/// Neighbours are found by index arithmetic. Comparing rounded values instead
/// used to drop neighbours for steps such as 0.3 degrees.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Grid {
    start: f64,
    step: f64,
    len: usize,
    /// The last sample is followed by the first one (a full turn).
    circular: bool,
}

impl Grid {
    /// A grid with one sample.
    pub(crate) const fn single(value: f64) -> Self {
        Self {
            start: value,
            step: 0.0,
            len: 1,
            circular: false,
        }
    }

    /// The full turn `[-180, 180)`. The step is reduced if needed to divide the
    /// turn evenly.
    pub(crate) fn full_turn(max_step: f64) -> Self {
        let len = (360.0 / max_step - 1e-3).ceil().max(1.0);
        Self {
            start: -180.0,
            step: 360.0 / len,
            len: len as usize,
            circular: true,
        }
    }

    /// The closed range `[min, max]`. The step is reduced if needed so that both
    /// ends are samples.
    pub(crate) fn range(min: f64, max: f64, max_step: f64) -> Self {
        let intervals = ((max - min) / max_step - 1e-3).ceil().max(0.0);
        if intervals == 0.0 {
            return Self::single(0.5 * (min + max));
        }
        Self {
            start: min,
            step: (max - min) / intervals,
            len: intervals as usize + 1,
            circular: false,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn step(&self) -> f64 {
        self.step
    }

    pub(crate) fn value_at(&self, index: usize) -> f64 {
        self.start + index as f64 * self.step
    }

    /// Indices of the sample nearest to `value` and its direct neighbours.
    pub(crate) fn around(&self, value: f64) -> Vec<usize> {
        if self.len == 1 {
            return vec![0];
        }
        let nearest = ((value - self.start) / self.step).round() as i64;
        let len = self.len as i64;
        if self.circular {
            if len <= 3 {
                return (0..self.len).collect();
            }
            return (nearest - 1..=nearest + 1)
                .map(|i| i.rem_euclid(len) as usize)
                .collect();
        }
        let nearest = nearest.clamp(0, len - 1);
        ((nearest - 1).max(0) as usize..=(nearest + 1).min(len - 1) as usize).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::Grid;

    #[test]
    fn every_sample_has_both_neighbours() {
        for step in [0.1, 0.2, 0.3, 0.5, 0.7, 7.0, 10.0, 33.0] {
            let grid = Grid::full_turn(step);
            assert!(grid.step() <= step + 1e-9);
            assert!((grid.step() * grid.len() as f64 - 360.0).abs() < 1e-9);
            for i in 0..grid.len() {
                let (before, after) = ((i + grid.len() - 1) % grid.len(), (i + 1) % grid.len());
                assert_eq!(grid.around(grid.value_at(i)), [before, i, after]);
            }
        }
    }

    #[test]
    fn exact_divisors_keep_their_step() {
        assert_eq!(Grid::full_turn(0.3).len(), 1200);
        assert_eq!(Grid::full_turn(10.0).len(), 36);
        assert_eq!(Grid::full_turn(10.0).value_at(18), 0.0);
        assert_eq!(Grid::range(-15.0, 15.0, 0.1).len(), 301);
    }

    #[test]
    fn ranges_include_both_ends() {
        let grid = Grid::range(0.8, 1.25, 0.1);
        assert_eq!(grid.len(), 6);
        assert!((grid.value_at(5) - 1.25).abs() < 1e-12);
        assert_eq!(grid.around(0.8), [0, 1]);
        assert_eq!(grid.around(1.25), [4, 5]);
        assert_eq!(Grid::range(3.0, 3.0, 1.0), Grid::single(3.0));
    }

    #[test]
    fn small_circles_have_no_duplicates() {
        assert_eq!(Grid::full_turn(180.0).around(0.0), [0, 1]);
        assert_eq!(Grid::full_turn(120.0).around(0.0), [0, 1, 2]);
    }
}
