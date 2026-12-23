use crate::{InputError, Point};

#[derive(Clone, Copy, Debug)]
pub struct ResampleOptions {
    pub fps: f64,
    pub min_conf: f64,
}

impl Default for ResampleOptions {
    fn default() -> Self {
        Self {
            fps: 15.0,
            min_conf: 0.3,
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct ResampledClip {
    pub times: Vec<f64>,
    pub keypoints: Vec<Vec<Point>>,
    pub scores: Vec<Vec<f64>>,
    pub labels: Option<Vec<i64>>,
}

/// Resample a clip with finite, nondecreasing timestamps onto a uniform grid.
/// Each row copies the nearest frame, so every position was really observed and nothing is
/// interpolated. A joint unseen in that frame stays zero until a frame shows it again, and
/// so does a whole row more than one step from every frame.
pub fn resample_clip(
    times: &[f64],
    keypoints: &[Vec<Point>],
    scores: &[Vec<f64>],
    labels: Option<&[i64]>,
    options: ResampleOptions,
) -> Result<ResampledClip, InputError> {
    let Some(&start) = times.first() else {
        return Err(InputError::EmptyClip);
    };
    let joints = keypoints.first().map_or(0, Vec::len);
    if keypoints.len() != times.len()
        || scores.len() != times.len()
        || keypoints.iter().any(|row| row.len() != joints)
        || scores.iter().any(|row| row.len() != joints)
        || labels.is_some_and(|values| values.len() != times.len())
    {
        return Err(InputError::Shape);
    }
    let end = times[times.len() - 1];
    let extent = ((end - start) * options.fps + 1e-9).floor();
    if !options.fps.is_finite()
        || options.fps <= 0.0
        || !extent.is_finite()
        || extent >= isize::MAX as f64
        || times.iter().any(|t| !t.is_finite())
        || times.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(InputError::Grid);
    }

    let frames = extent as usize + 1;
    let mut grid = Vec::new();
    grid.try_reserve_exact(frames)
        .map_err(|_| InputError::Grid)?;
    grid.extend((0..frames).map(|frame| start + frame as f64 / options.fps));
    let mut out_points = vec![vec![[0.0; 2]; joints]; frames];
    let mut out_scores = vec![vec![0.0; joints]; frames];
    let sources: Vec<usize> = grid
        .iter()
        .map(|&time| nearest_frame(times, time))
        .collect();
    // One step of tolerance keeps slower cameras usable; a longer stall is missing data.
    let tolerance = 1.0 / options.fps + 1e-9;
    for (row, (&time, &source)) in grid.iter().zip(&sources).enumerate() {
        if (time - times[source]).abs() > tolerance {
            continue;
        }
        for joint in 0..joints {
            let point = keypoints[source][joint];
            let score = scores[source][joint];
            if score >= options.min_conf && point.iter().all(|coordinate| coordinate.is_finite()) {
                out_points[row][joint] = point;
                out_scores[row][joint] = score;
            }
        }
    }

    let out_labels = labels.map(|values| sources.iter().map(|&source| values[source]).collect());
    Ok(ResampledClip {
        times: grid,
        keypoints: out_points,
        scores: out_scores,
        labels: out_labels,
    })
}

fn nearest_frame(times: &[f64], time: f64) -> usize {
    let right = times.partition_point(|&sample| sample < time);
    if right == 0 {
        return 0;
    }
    let left = right - 1;
    let distance = time - times[left];
    if right == times.len() || distance <= times[right] - time {
        // NumPy's argmin takes the first tied distance, even when subtraction rounds to a tie.
        times[..right].partition_point(|&sample| time - sample > distance)
    } else {
        right
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stall_is_masked_while_rows_beside_a_frame_repeat_it() {
        let clip = resample_clip(
            &[0.0, 2.0],
            &[vec![[2.0, 4.0]], vec![[6.0, 8.0]]],
            &[vec![1.0], vec![0.5]],
            Some(&[1, 2]),
            ResampleOptions {
                fps: 2.0,
                ..ResampleOptions::default()
            },
        )
        .unwrap();
        assert_eq!(clip.times, [0.0, 0.5, 1.0, 1.5, 2.0]);
        let (first, lost, second) = ([[2.0, 4.0]], [[0.0, 0.0]], [[6.0, 8.0]]);
        assert_eq!(clip.keypoints, [first, first, lost, second, second]);
        assert_eq!(clip.scores, [[1.0], [1.0], [0.0], [0.5], [0.5]]);
        assert_eq!(clip.labels.as_deref(), Some([1, 1, 1, 2, 2].as_slice()));
    }

    #[test]
    fn a_lost_joint_stays_missing_until_it_is_seen_again() {
        let clip = resample_clip(
            &[0.0, 0.125, 0.25, 0.375],
            &[
                vec![[2.0, 4.0], [1.0, 1.0]],
                vec![[f64::NAN, 0.0], [2.0, 1.0]],
                vec![[5.0, 7.0], [3.0, 1.0]],
                vec![[6.0, 8.0], [4.0, 1.0]],
            ],
            &[
                vec![0.5, 1.0],
                vec![1.0, 1.0],
                vec![0.29, 1.0],
                vec![1.0, 1.0],
            ],
            None,
            ResampleOptions {
                fps: 8.0,
                ..ResampleOptions::default()
            },
        )
        .unwrap();
        let joint =
            |index: usize| -> Vec<Point> { clip.keypoints.iter().map(|row| row[index]).collect() };
        assert_eq!(joint(0), [[2.0, 4.0], [0.0, 0.0], [0.0, 0.0], [6.0, 8.0]]);
        assert_eq!(joint(1), [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0]]);
        assert_eq!(
            clip.scores,
            [[0.5, 1.0], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0]]
        );
        assert_eq!(clip.labels, None);
    }

    #[test]
    fn nearest_frame_prefers_the_first_label_when_distances_round_to_a_tie() {
        assert_eq!(nearest_frame(&[0.0, 2.0_f64.powi(-54), 2.0], 1.0), 0);
    }
}
