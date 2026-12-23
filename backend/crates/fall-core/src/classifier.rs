//! Window classifiers. Rows are feature rows from [`crate::features::build_features`].

use crate::monitor::Label;

/// Rows a classifier sees at once: two seconds at 15 fps.
pub const WINDOW: usize = 30;

pub trait FallClassifier {
    /// Label the end of a window of [`WINDOW`] rows, oldest first.
    fn classify(&mut self, window: &[Vec<f32>]) -> Label;
}

const HIP_HEIGHT: usize = 0;
const TORSO_SIN: usize = 2;
const TORSO_COS: usize = 3;

/// Threshold rules that work before a model is trained. A fall is a sudden hip drop that
/// ends with the torso near horizontal. The start posture is ignored because people also
/// fall out of bed.
#[derive(Clone, Copy, Debug)]
pub struct HeuristicFallDetector {
    pub min_quality: f32,
    /// Below this cosine the torso counts as down. 0.5 is 60 degrees from vertical.
    pub down_cos: f32,
    /// Hip drop, as a fraction of image height, that counts as sudden.
    pub drop: f32,
    /// Rows within which the drop has to happen.
    pub drop_rows: usize,
    /// Rows at the end of the window that decide the current posture.
    pub recent_rows: usize,
}

impl Default for HeuristicFallDetector {
    fn default() -> Self {
        Self {
            min_quality: 0.3,
            down_cos: 0.5,
            drop: 0.12,
            drop_rows: 12,
            recent_rows: 8,
        }
    }
}

impl FallClassifier for HeuristicFallDetector {
    fn classify(&mut self, window: &[Vec<f32>]) -> Label {
        // An unseen hip reads as height zero, which looks like the floor, so drop those rows.
        let visible: Vec<(usize, &Vec<f32>)> = window
            .iter()
            .enumerate()
            .filter(|(_, row)| torso_seen(row) && row[row.len() - 1] >= self.min_quality)
            .collect();
        let recent_start = window.len().saturating_sub(self.recent_rows);
        let recent = &visible[visible.partition_point(|&(row, _)| row < recent_start)..];
        if recent.is_empty() || recent.len() * 2 < self.recent_rows {
            return Label::Unknown;
        }
        if median(recent.iter().map(|(_, row)| row[TORSO_COS])) >= self.down_cos {
            return Label::Other;
        }

        // Smooth over three visible rows so one misplaced joint is not a drop.
        let hips: Vec<(usize, f32)> = visible
            .windows(3)
            .map(|rows| {
                (
                    rows[1].0,
                    median(rows.iter().map(|(_, row)| row[HIP_HEIGHT])),
                )
            })
            .collect();
        let sudden = hips.iter().enumerate().any(|(index, &(start, height))| {
            hips[index + 1..]
                .iter()
                .take_while(|(end, _)| end - start <= self.drop_rows)
                .any(|(_, lower)| height - lower >= self.drop)
        });
        if sudden { Label::Fall } else { Label::Fallen }
    }
}

/// Sine and cosine are both zero only when the shoulders or hips were not visible.
pub(crate) fn torso_seen(row: &[f32]) -> bool {
    row[TORSO_SIN] != 0.0 || row[TORSO_COS] != 0.0
}

/// Torso tilt in degrees: 0 upright, 90 horizontal, 180 upside down.
pub(crate) fn torso_angle(row: &[f32]) -> Option<f32> {
    torso_seen(row).then(|| row[TORSO_SIN].abs().atan2(row[TORSO_COS]).to_degrees())
}

fn median(values: impl Iterator<Item = f32>) -> f32 {
    let mut sorted: Vec<f32> = values.collect();
    sorted.sort_by(f32::total_cmp);
    sorted[sorted.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Version A rows from `(hip_height, torso_cos, quality)`.
    fn rows(frames: impl IntoIterator<Item = (f32, f32, f32)>) -> Vec<Vec<f32>> {
        frames
            .into_iter()
            .map(|(hip, cos, quality)| {
                let sin = if quality > 0.0 {
                    (1.0 - cos * cos).sqrt()
                } else {
                    0.0
                };
                vec![hip, 0.0, sin, cos, 1.0, 0.5, 0.5, quality]
            })
            .collect()
    }

    fn label(frames: impl IntoIterator<Item = (f32, f32, f32)>) -> Label {
        HeuristicFallDetector::default().classify(&rows(frames))
    }

    /// `WINDOW` frames that move linearly between two postures over `steps` rows.
    fn shift(from: (f32, f32), to: (f32, f32), steps: usize) -> Vec<(f32, f32, f32)> {
        (0..WINDOW)
            .map(|row| {
                let start = WINDOW - 10 - steps;
                let part = (row.saturating_sub(start) as f32 / steps as f32).min(1.0);
                let mix = |a: f32, b: f32| a + (b - a) * part;
                (mix(from.0, to.0), mix(from.1, to.1), 0.8)
            })
            .collect()
    }

    #[test]
    fn a_sudden_drop_to_horizontal_is_a_fall_from_standing_or_from_bed() {
        assert_eq!(label(shift((0.5, 1.0), (0.2, 0.1), 8)), Label::Fall);
        assert_eq!(label(shift((0.33, 0.0), (0.17, 0.2), 8)), Label::Fall);
    }

    #[test]
    fn slow_or_upright_descents_are_not_falls() {
        assert_eq!(label(shift((0.4, 1.0), (0.35, 0.0), 20)), Label::Fallen);
        assert_eq!(label(shift((0.5, 1.0), (0.3, 0.95), 8)), Label::Other);
        assert_eq!(label(vec![(0.5, 1.0, 0.9); WINDOW]), Label::Other);
    }

    #[test]
    fn missing_people_are_unknown_and_never_look_like_a_drop() {
        assert_eq!(label(vec![(0.0, 0.0, 0.0); WINDOW]), Label::Unknown);
        let mut gap = vec![(0.35, 0.1, 0.8); WINDOW];
        gap[12..18].fill((0.0, 0.0, 0.0));
        assert_eq!(label(gap), Label::Fallen);
    }

    #[test]
    fn torso_angle_runs_from_upright_to_inverted() {
        let angle = |cos| torso_angle(&rows([(0.5, cos, 1.0)])[0]).unwrap().round();
        assert_eq!([angle(1.0), angle(0.0), angle(-1.0)], [0.0, 90.0, 180.0]);
        assert_eq!(torso_angle(&rows([(0.0, 0.0, 0.0)])[0]), None);
    }
}
