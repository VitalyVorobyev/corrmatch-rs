//! Candidate selection: top-K and non-maximum suppression.

use crate::bank::PoseIndex;
use std::cmp::Ordering;

/// A scored pose at one pyramid level. Positions are anchor coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Candidate {
    pub(crate) x: i32,
    pub(crate) y: i32,
    pub(crate) pose: PoseIndex,
    pub(crate) score: f32,
}

/// Total order: best score first, ties broken by position and pose. Because it
/// is total, selections do not depend on the order candidates arrive in.
pub(crate) fn best_first(a: &Candidate, b: &Candidate) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| (a.y, a.x, a.pose).cmp(&(b.y, b.x, b.pose)))
}

/// Keeps the `k` best candidates.
pub(crate) struct TopK {
    k: usize,
    /// Sorted, best first.
    items: Vec<Candidate>,
}

impl TopK {
    pub(crate) fn new(k: usize) -> Self {
        Self {
            k,
            items: Vec::with_capacity(k.min(1024) + 1),
        }
    }

    pub(crate) fn push(&mut self, candidate: Candidate) {
        if self.items.len() == self.k {
            match self.items.last() {
                Some(worst) if best_first(&candidate, worst).is_lt() => {}
                _ => return,
            }
        }
        let at = self
            .items
            .partition_point(|item| best_first(item, &candidate).is_lt());
        self.items.insert(at, candidate);
        self.items.truncate(self.k);
    }

    pub(crate) fn into_vec(self) -> Vec<Candidate> {
        self.items
    }
}

/// Greedy non-maximum suppression: walks the candidates best first and keeps up
/// to `limit` of them that are more than `radius` apart (Chebyshev distance).
pub(crate) fn suppress(
    mut candidates: Vec<Candidate>,
    radius: u32,
    limit: usize,
) -> Vec<Candidate> {
    candidates.sort_unstable_by(best_first);
    let mut kept: Vec<Candidate> = Vec::new();
    for candidate in candidates {
        if kept.len() == limit {
            break;
        }
        let near = |other: &Candidate| {
            candidate.x.abs_diff(other.x) <= radius && candidate.y.abs_diff(other.y) <= radius
        };
        if !kept.iter().any(near) {
            kept.push(candidate);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(x: i32, y: i32, score: f32) -> Candidate {
        Candidate {
            x,
            y,
            pose: PoseIndex { scale: 0, angle: 0 },
            score,
        }
    }

    #[test]
    fn topk_is_independent_of_arrival_order() {
        let items: Vec<_> = (0..20)
            .map(|i| candidate(i, 0, ((i * 7) % 5) as f32))
            .collect();
        let select = |items: &mut dyn Iterator<Item = Candidate>| {
            let mut top = TopK::new(6);
            items.for_each(|c| top.push(c));
            top.into_vec()
        };
        let forward = select(&mut items.iter().copied());
        assert_eq!(forward, select(&mut items.iter().rev().copied()));
        let mut sorted = items;
        sorted.sort_by(best_first);
        assert_eq!(forward, sorted[..6]);
    }

    #[test]
    fn suppression_keeps_the_best_of_each_cluster() {
        let kept = suppress(
            vec![
                candidate(10, 10, 0.8),
                candidate(12, 9, 0.9),
                candidate(13, 9, 0.7),
                candidate(30, 10, 0.5),
            ],
            2,
            8,
        );
        assert_eq!(kept, vec![candidate(12, 9, 0.9), candidate(30, 10, 0.5)]);
    }
}
