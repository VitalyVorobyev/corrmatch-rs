//! Coarse-to-fine matching.
//!
//! The coarsest pyramid level is searched exhaustively over position and pose.
//! The best local maxima are then followed down the pyramid, each time
//! searching a small neighbourhood, and localized to a fraction of a pixel at
//! full resolution.

pub(crate) mod candidates;
mod least_squares;
mod refine;

use crate::bank::{CompiledTemplate, PoseAxis, PoseIndex};
use crate::config::MatchConfig;
use crate::image::pyramid::Pyramid;
use crate::image::ImageView;
use crate::kernel::scan::{Placements, ScoreParams, Scorer};
use crate::kernel::window::WindowSums;
use crate::pixel::Pixel;
use crate::search::candidates::{suppress, Candidate, TopK};
use crate::search::least_squares::Placement;
use crate::search::refine::peak_offset;
use crate::template::plan::TemplatePlan;
use crate::template::sampler::Pose;
use crate::util::math::wrap_deg;
use crate::util::{par, CorrMatchError, CorrMatchResult};
use std::sync::Arc;

/// Rows per task when a single pose is scanned in parallel.
const ROWS_PER_TASK: usize = 16;

/// The coarsest level keeps this many times `beam_width` candidates.
///
/// Fine patterns lose most of their contrast there, and their score depends on
/// how the object falls on the coarse pixel grid. The true position can then
/// rank behind dozens of others, but one level finer it is back on top.
const COARSE_BEAM_FACTOR: usize = 4;

/// Local maxima kept per pose when following a candidate to a finer level.
const PEAKS_PER_POSE: usize = 4;

/// A located template.
///
/// Coordinates are in pixels with pixel centres at integers, so the centre of a
/// `w` pixel wide object whose first column is 0 is `(w - 1) / 2`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct Match {
    /// Column of the template centre.
    pub center_x: f32,
    /// Row of the template centre.
    pub center_y: f32,
    /// Column of the template's top-left pixel, ignoring rotation and scale:
    /// `center_x - (template_width - 1) / 2`.
    pub x: f32,
    /// Row of the template's top-left pixel, ignoring rotation and scale:
    /// `center_y - (template_height - 1) / 2`.
    pub y: f32,
    /// Rotation about the centre in `[-180, 180)` degrees. Positive angles turn
    /// +x towards +y, clockwise on screen.
    pub angle_deg: f32,
    /// Size of the object relative to the template.
    pub scale: f32,
    /// Score, higher is better; see [`Metric`](crate::Metric).
    pub score: f32,
}

/// Finds a compiled template in images.
#[derive(Clone, Debug)]
pub struct Matcher<P = u8> {
    compiled: Arc<CompiledTemplate<P>>,
    cfg: MatchConfig,
}

impl<P: Pixel> Matcher<P> {
    /// Creates a matcher.
    ///
    /// Pass an `Arc<CompiledTemplate>` to share one compiled template between
    /// several matchers. Returns an error if the configuration is invalid.
    pub fn new(
        compiled: impl Into<Arc<CompiledTemplate<P>>>,
        cfg: MatchConfig,
    ) -> CorrMatchResult<Self> {
        cfg.validate()?;
        Ok(Self {
            compiled: compiled.into(),
            cfg,
        })
    }

    /// Returns the compiled template.
    pub fn template(&self) -> &Arc<CompiledTemplate<P>> {
        &self.compiled
    }

    /// Returns the configuration.
    pub fn config(&self) -> &MatchConfig {
        &self.cfg
    }

    /// Returns the best match.
    ///
    /// `None` means that nothing reached `min_score`, that the template does
    /// not fit into the image or region, or that every window is flat.
    pub fn best_match(&self, image: ImageView<'_, P>) -> CorrMatchResult<Option<Match>> {
        Ok(self.top_matches(image, 1)?.pop())
    }

    /// Returns up to `k` matches, best first.
    ///
    /// Returns an error if the configured region exceeds the image or an `f32`
    /// image contains NaN or infinity.
    pub fn top_matches(&self, image: ImageView<'_, P>, k: usize) -> CorrMatchResult<Vec<Match>> {
        let _span = trace_span!(
            "match_image",
            width = image.width(),
            height = image.height()
        )
        .entered();
        let (image, offset) = match self.cfg.region {
            Some(r) => (image.roi(r.x, r.y, r.width, r.height)?, (r.x, r.y)),
            None => (image, (0, 0)),
        };
        if !image.is_finite() {
            return Err(CorrMatchError::NonFinitePixel);
        }
        if k == 0 {
            return Ok(Vec::new());
        }

        let shorter = self.compiled.width().min(self.compiled.height());
        let search = Search {
            compiled: &self.compiled,
            pyramid: Pyramid::build(image, self.compiled.num_levels()),
            cfg: &self.cfg,
            min_distance: self.cfg.min_distance.unwrap_or(shorter / 4),
            beam: self.cfg.beam_width.max(k),
        };
        let coarsest = search.pyramid.num_levels() - 1;
        let mut candidates = search.coarse(coarsest);
        trace_event!("coarse_candidates", count = candidates.len());
        for level in (0..coarsest).rev() {
            candidates = search.descend(level, &candidates);
            trace_event!("refined_candidates", count = candidates.len());
        }
        Ok(search.localize_best(candidates, k, offset))
    }
}

/// State shared by all stages of one search.
struct Search<'a, P: Pixel> {
    compiled: &'a CompiledTemplate<P>,
    pyramid: Pyramid<'a, P>,
    cfg: &'a MatchConfig,
    /// Suppression distance at full resolution.
    min_distance: usize,
    beam: usize,
}

/// Inclusive range of anchor positions.
#[derive(Clone, Copy, Debug)]
struct Anchors {
    x: (i32, i32),
    y: (i32, i32),
}

impl Anchors {
    fn around(x: i32, y: i32, radius: i32) -> Self {
        Self {
            x: (x - radius, x + radius),
            y: (y - radius, y + radius),
        }
    }

    /// Restricts the anchors to placements of `plan` inside the image.
    fn placements<P: Pixel>(
        &self,
        plan: &TemplatePlan<P>,
        image: &ImageView<'_, P>,
    ) -> Option<Placements> {
        let axis = |(low, high): (i32, i32), origin: i32, size: usize, limit: usize| {
            let max = i32::try_from(limit.checked_sub(size)?).unwrap_or(i32::MAX);
            let low = low.saturating_add(origin).max(0);
            let high = high.saturating_add(origin).min(max);
            (low <= high).then_some((low as usize, high as usize))
        };
        let (x0, x1) = axis(self.x, plan.origin().0, plan.width(), image.width())?;
        let (y0, y1) = axis(self.y, plan.origin().1, plan.height(), image.height())?;
        Some(Placements { x0, y0, x1, y1 })
    }
}

/// A rendered pose with the placements to score.
struct Task<P> {
    pose: PoseIndex,
    plan: Arc<TemplatePlan<P>>,
    area: Placements,
}

impl<P: Pixel> Search<'_, P> {
    fn params(&self) -> ScoreParams {
        ScoreParams {
            metric: self.cfg.metric,
            min_variance: f64::from(self.cfg.min_variance),
        }
    }

    /// Suppression radius in pixels of a level.
    ///
    /// Coarse positions are rounded, so two objects can look one pixel closer
    /// than they are. Only the finest level decides at the exact distance.
    fn radius(&self, level: usize) -> u32 {
        let distance = u32::try_from(self.min_distance).unwrap_or(u32::MAX);
        match level {
            0 => distance,
            _ => (distance >> level).saturating_sub(1).max(1),
        }
    }

    fn task(&self, level: usize, pose: PoseIndex, anchors: Anchors) -> Option<Task<P>> {
        let plan = self.compiled.plan(level, pose)?;
        let area = anchors.placements(&plan, &self.pyramid.level(level))?;
        Some(Task { pose, plan, area })
    }

    /// Collects the best local maxima of one task in rows `y0..=y1`: up to `k`
    /// from every block of [`ROWS_PER_TASK`] rows if `blocks` is set, else up to
    /// `k` in total.
    fn scan(
        &self,
        image: ImageView<'_, P>,
        sums: &WindowSums<P>,
        task: &Task<P>,
        rows: (usize, usize),
        k: usize,
        blocks: bool,
    ) -> Vec<Candidate> {
        let mut found = Vec::new();
        let mut best = TopK::new(k);
        let mut end = if blocks {
            rows.0 + ROWS_PER_TASK
        } else {
            usize::MAX
        };
        let origin = task.plan.origin();
        let scorer = Scorer {
            image,
            sums,
            plan: &task.plan,
            params: self.params(),
        };
        scorer.local_maxima(task.area, rows, |x, y, score| {
            while y >= end {
                found.append(&mut std::mem::replace(&mut best, TopK::new(k)).into_vec());
                end += ROWS_PER_TASK;
            }
            best.push(Candidate {
                x: x as i32 - origin.0,
                y: y as i32 - origin.1,
                pose: task.pose,
                score,
            });
        });
        found.append(&mut best.into_vec());
        found
    }

    /// Exhaustive search at the coarsest level.
    fn coarse(&self, level: usize) -> Vec<Candidate> {
        let image = self.pyramid.level(level);
        let everywhere = Anchors {
            x: (i32::MIN, i32::MAX),
            y: (i32::MIN, i32::MAX),
        };
        let parallel = self.cfg.parallel;
        let beam = self.beam.saturating_mul(COARSE_BEAM_FACTOR);
        let poses = self.compiled.poses(level, self.cfg.angles);
        let _span = trace_span!("coarse_search", level = level, poses = poses.len()).entered();
        let size = (image.width(), image.height());

        let found = if let [pose] = poses[..] {
            // Split the rows of the only pose instead.
            let Some(task) = self.task(level, pose, everywhere) else {
                return Vec::new();
            };
            let sums = WindowSums::build(image, (0, 0), size, task.plan.is_rectangle());
            // A block scores the rows next to it again, so use only one if
            // nothing runs in parallel. The candidates are the same.
            let rows = task.area.y1 - task.area.y0 + 1;
            let per_task = if parallel { ROWS_PER_TASK } else { rows };
            let blocks = (task.area.y0..=task.area.y1)
                .step_by(per_task)
                .map(|y0| (y0, (y0 + per_task - 1).min(task.area.y1)))
                .collect();
            par::map(parallel, blocks, |rows| {
                self.scan(image, &sums, &task, rows, beam, true)
            })
        } else {
            let sums = WindowSums::build(image, (0, 0), size, false);
            par::map(parallel, poses, |pose| {
                self.task(level, pose, everywhere)
                    .map_or_else(Vec::new, |task| {
                        let rows = (task.area.y0, task.area.y1);
                        self.scan(image, &sums, &task, rows, beam, false)
                    })
            })
        };
        suppress(found.concat(), self.radius(level), beam)
    }

    /// Follows candidates from level `level + 1` to `level`.
    fn descend(&self, level: usize, previous: &[Candidate]) -> Vec<Candidate> {
        let _span =
            trace_span!("refine_level", level = level, candidates = previous.len()).entered();
        let radius = self.cfg.roi_radius.min(1 << 20) as i32;
        let found = par::map(self.cfg.parallel, previous.to_vec(), |candidate| {
            let (x, y) = self.project(level, &candidate);
            let poses = self
                .compiled
                .finer_poses(level, candidate.pose, self.cfg.angles);
            let tasks = poses
                .into_iter()
                .filter_map(|pose| self.task(level, pose, Anchors::around(x, y, radius)))
                .collect();
            self.scan_together(level, tasks)
        });
        suppress(found.concat(), self.radius(level), self.beam)
    }

    /// Scans several poses around the same position with shared window sums.
    fn scan_together(&self, level: usize, tasks: Vec<Task<P>>) -> Vec<Candidate> {
        let Some(sums) = self.local_sums(level, &tasks) else {
            return Vec::new();
        };
        let image = self.pyramid.level(level);
        tasks
            .iter()
            .flat_map(|task| {
                let rows = (task.area.y0, task.area.y1);
                self.scan(image, &sums, task, rows, PEAKS_PER_POSE, false)
            })
            .collect()
    }

    /// Window sums over the pixels that `tasks` touch.
    fn local_sums(&self, level: usize, tasks: &[Task<P>]) -> Option<WindowSums<P>> {
        let x0 = tasks.iter().map(|t| t.area.x0).min()?;
        let y0 = tasks.iter().map(|t| t.area.y0).min()?;
        let x1 = tasks.iter().map(|t| t.area.x1 + t.plan.width()).max()?;
        let y1 = tasks.iter().map(|t| t.area.y1 + t.plan.height()).max()?;
        let rectangle = tasks.iter().all(|t| t.plan.is_rectangle());
        let image = self.pyramid.level(level);
        Some(WindowSums::build(
            image,
            (x0, y0),
            (x1 - x0, y1 - y0),
            rectangle,
        ))
    }

    /// Anchor at `level` of a candidate found one level above.
    fn project(&self, level: usize, candidate: &Candidate) -> (i32, i32) {
        let coarse = self.compiled.geometry(level + 1);
        let fine = self.compiled.geometry(level);
        // Pixel `x` covers `2x` and `2x + 1`, so its centre maps to `2x + 0.5`.
        let axis = |anchor: i32, coarse: f64, fine: f64| {
            (2.0 * (f64::from(anchor) + coarse) + 0.5 - fine).round() as i32
        };
        (
            axis(candidate.x, coarse.offset.0, fine.offset.0),
            axis(candidate.y, coarse.offset.1, fine.offset.1),
        )
    }

    /// Localizes candidates, sorted best first, and returns the `k` best matches.
    ///
    /// Refining the pose raises scores by different amounts, so candidates past
    /// the first `k` are localized too, as long as they may still catch up.
    fn localize_best(
        &self,
        mut candidates: Vec<Candidate>,
        k: usize,
        offset: (usize, usize),
    ) -> Vec<Match> {
        let axes = self.compiled.pose_axes(self.cfg.angles);
        let margin = self.compiled.refinement_margin(self.cfg.metric);
        let min_score = self.cfg.min_score.unwrap_or(f32::NEG_INFINITY);
        let mut found: Vec<Localized> = Vec::new();
        let mut count = k.min(candidates.len());
        loop {
            let batch = candidates.drain(..count).collect();
            let localized = par::map(self.cfg.parallel, batch, |c| self.localize(c, &axes));
            found.extend(localized.into_iter().flatten());
            // The sort is stable, so ties keep the order of the candidates.
            found.sort_by(|a, b| b.score.total_cmp(&a.score));
            let kept = self.select(&mut found, k, min_score, &axes);
            let last = kept.get(k - 1).map(|m| m.score);
            count = candidates
                .iter()
                .map(|c| c.score + margin)
                .take_while(|&most| last.map_or(most >= min_score, |last| most > last))
                .count();
            if count == 0 {
                return kept.iter().map(|m| self.report(m, offset)).collect();
            }
        }
    }

    /// The first `k` of `found`, sorted best first, that reach `min_score` and are
    /// further than the minimum distance from all better ones.
    ///
    /// Scores are final before the least-squares fit, so only these need it.
    fn select(
        &self,
        found: &mut [Localized],
        k: usize,
        min_score: f32,
        axes: &[PoseAxis],
    ) -> Vec<Localized> {
        let distance = f64::from(u32::try_from(self.min_distance).unwrap_or(u32::MAX));
        let mut kept: Vec<Localized> = Vec::new();
        let end = found.partition_point(|m| m.score >= min_score);
        let mut rest = &mut found[..end];
        while kept.len() < k && !rest.is_empty() {
            let (next, later) = rest.split_at_mut(rest.len().min(k - kept.len()));
            let fitted = par::map(self.cfg.parallel, next.to_vec(), |m| self.fit(m, axes));
            next.copy_from_slice(&fitted);
            for m in fitted {
                let near = |o: &Localized| {
                    let (dx, dy) = (m.at.x - o.at.x, m.at.y - o.at.y);
                    dx.abs() <= distance && dy.abs() <= distance
                };
                if !kept.iter().any(near) {
                    kept.push(m);
                }
            }
            rest = later;
        }
        kept
    }

    /// Fits position and pose to the pixels, unless that is done or disabled.
    fn fit(&self, mut m: Localized, axes: &[PoseAxis]) -> Localized {
        if !m.fitted && self.cfg.least_squares {
            let image = self.pyramid.level(0);
            if let Some(end) = least_squares::refine(self.compiled.sampler(), image, m.at, axes) {
                m.at = self.inside(end, m.at);
            }
        }
        m.fitted = true;
        m
    }

    /// Moves `at` so that the template lies inside the image, as at `start`.
    fn inside(&self, at: Placement, start: Placement) -> Placement {
        let image = self.pyramid.level(0);
        let (sin, cos) = at.pose.angle_deg.to_radians().sin_cos();
        let (sin, cos) = (sin.abs() * at.pose.scale, cos.abs() * at.pose.scale);
        let (half_x, half_y) = self.half();
        let clamp = |v: f64, start: f64, reach: f64, size: usize| {
            let last = (size - 1) as f64 - reach;
            v.clamp(reach.min(start), last.max(start))
        };
        Placement {
            x: clamp(at.x, start.x, cos * half_x + sin * half_y, image.width()),
            y: clamp(at.y, start.y, sin * half_x + cos * half_y, image.height()),
            ..at
        }
    }

    /// Distance from the template's first to its middle column and row.
    fn half(&self) -> (f64, f64) {
        (
            0.5 * (self.compiled.width() - 1) as f64,
            0.5 * (self.compiled.height() - 1) as f64,
        )
    }

    /// The match in the coordinates of the whole image. `offset` is the position
    /// of the searched region.
    fn report(&self, m: &Localized, offset: (usize, usize)) -> Match {
        let half = self.half();
        let (x, y) = (m.at.x + offset.0 as f64, m.at.y + offset.1 as f64);
        Match {
            center_x: x as f32,
            center_y: y as f32,
            x: (x - half.0) as f32,
            y: (y - half.1) as f32,
            angle_deg: wrap_deg(m.at.pose.angle_deg as f32),
            scale: m.at.pose.scale as f32,
            score: m.score,
        }
    }

    /// Refines a full-resolution candidate beyond the search grid.
    ///
    /// For angle and scale in turn, the step is halved until it reaches the
    /// configured minimum, moving whenever a neighbour scores higher. Parabolas
    /// through the neighbouring scores then give the pose and, for that pose,
    /// the position.
    ///
    /// Returns `None` if no pose within the limits fits the image.
    fn localize(&self, best: Candidate, axes: &[PoseAxis]) -> Option<Localized> {
        let _span = trace_span!("final_refinement").entered();
        let mut at = Located {
            x: best.x,
            y: best.y,
            pose: self.compiled.pose(0, best.pose),
            score: best.score,
        };
        for axis in axes {
            // The grid extends up to half a step beyond the limits.
            let limited = axis.limited(at.pose)?;
            if limited != at.pose {
                let unscored = Located {
                    score: f32::NEG_INFINITY,
                    ..at
                };
                at = self.climb(unscored, Some(limited));
                if at.score == f32::NEG_INFINITY {
                    return None;
                }
            }
            let mut step = axis.grid_step;
            while step > axis.min_step {
                step = (0.5 * step).max(axis.min_step);
                let centre = at.pose;
                at = self.climb(at, axis.shifted(centre, -step));
                at = self.climb(at, axis.shifted(centre, step));
            }
            let beside = |step| {
                axis.shifted(at.pose, step)
                    .and_then(|pose| self.neighbourhood(&at, pose))
                    .map_or(f32::NEG_INFINITY, |scores| scores[1][1])
            };
            let shift = f64::from(peak_offset(beside(-step), at.score, beside(step)));
            at = self.climb(at, axis.shifted(at.pose, step * shift));
        }

        let scores = self
            .neighbourhood(&at, at.pose)
            .unwrap_or([[f32::NEG_INFINITY; 3]; 3]);
        let shift_x = peak_offset(scores[1][0], scores[1][1], scores[1][2]);
        let shift_y = peak_offset(scores[0][1], scores[1][1], scores[2][1]);
        let anchor = self.compiled.geometry(0).anchor;
        let half = self.half();
        Some(Localized {
            at: Placement {
                x: f64::from(at.x - anchor.0) + f64::from(shift_x) + half.0,
                y: f64::from(at.y - anchor.1) + f64::from(shift_y) + half.1,
                pose: at.pose,
            },
            score: at.score,
            fitted: false,
        })
    }

    /// Moves to `pose`, and to the best placement next to the current one, if
    /// that improves the score.
    fn climb(&self, at: Located, pose: Option<Pose>) -> Located {
        let mut best = at;
        let Some(pose) = pose else {
            return best;
        };
        if let Some(scores) = self.neighbourhood(&at, pose) {
            for (y, row) in (at.y - 1..).zip(scores) {
                for (x, score) in (at.x - 1..).zip(row) {
                    if score > best.score {
                        best = Located { x, y, pose, score };
                    }
                }
            }
        }
        best
    }

    /// Full-resolution scores of `pose` at the 3x3 placements around `at`.
    /// Placements outside the image score negative infinity.
    fn neighbourhood(&self, at: &Located, pose: Pose) -> Option<[[f32; 3]; 3]> {
        let plan = self.compiled.render(0, pose)?;
        let image = self.pyramid.level(0);
        let area = Anchors::around(at.x, at.y, 1).placements(&plan, &image)?;
        let columns = area.x1 - area.x0 + 1;
        let size = (
            area.x1 - area.x0 + plan.width(),
            area.y1 - area.y0 + plan.height(),
        );
        let sums = WindowSums::build(image, (area.x0, area.y0), size, plan.is_rectangle());
        let scorer = Scorer {
            image,
            sums: &sums,
            plan: &plan,
            params: self.params(),
        };
        let mut buffers = scorer.buffers(columns);
        let mut scores = [[f32::NEG_INFINITY; 3]; 3];
        let left = (area.x0 as i32 - plan.origin().0 - (at.x - 1)) as usize;
        let top = (area.y0 as i32 - plan.origin().1 - (at.y - 1)) as usize;
        for (y, row) in (area.y0..=area.y1).zip(&mut scores[top..]) {
            scorer.score_row(area.x0, y, &mut buffers, &mut row[left..left + columns]);
        }
        Some(scores)
    }
}

/// A full-resolution placement with a pose that need not lie on the grid.
#[derive(Clone, Copy, Debug)]
struct Located {
    x: i32,
    y: i32,
    pose: Pose,
    score: f32,
}

/// A match in the coordinates of the searched region.
#[derive(Clone, Copy, Debug)]
struct Localized {
    at: Placement,
    score: f32,
    /// The least-squares fit has been done.
    fitted: bool,
}
