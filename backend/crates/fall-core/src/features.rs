use crate::{InputError, Point};

const JOINTS: usize = 17;
const SHOULDERS: [usize; 2] = [5, 6];
const HIPS: [usize; 2] = [11, 12];
const CORE_JOINTS: [usize; 13] = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureVersion {
    A,
    B,
    C,
}

impl FeatureVersion {
    pub const fn width(self) -> usize {
        match self {
            Self::A => 8,
            Self::B => 34,
            Self::C => 76,
        }
    }
}

/// Build frame features from COCO-17 keypoints in pixels and the image height.
/// Rows follow the A, B, or C layout, with `quality` at the end of each row.
pub fn build_features(
    keypoints: &[Vec<Point>],
    scores: &[Vec<f64>],
    image_height: f64,
    fps: f64,
    min_conf: f64,
    version: FeatureVersion,
) -> Result<Vec<Vec<f32>>, InputError> {
    if keypoints.len() != scores.len()
        || keypoints.iter().any(|points| points.len() != JOINTS)
        || scores.iter().any(|confidence| confidence.len() != JOINTS)
    {
        return Err(InputError::Shape);
    }

    let mut output = Vec::with_capacity(keypoints.len());
    let mut previous: Option<FramePose> = None;
    for (points, confidence) in keypoints.iter().zip(scores) {
        let frame = FramePose::new(points, confidence, min_conf, image_height);
        let mut row = Vec::with_capacity(version.width());
        row.extend(
            frame
                .signals(points, previous.as_ref(), image_height, fps)
                .map(|value| value as f32),
        );
        match version {
            FeatureVersion::A => {}
            FeatureVersion::B => {
                for joint in CORE_JOINTS {
                    row.extend(frame.relative[joint].map(|value| value as f32));
                }
            }
            FeatureVersion::C => {
                row.extend(frame.relative.iter().flatten().map(|&value| value as f32));
                for (joint, point) in frame.relative.iter().enumerate() {
                    let velocity = match &previous {
                        Some(prior) if frame.has_joint(joint) && prior.has_joint(joint) => {
                            std::array::from_fn(|axis| {
                                ((point[axis] - prior.relative[joint][axis]) * fps)
                                    .clamp(-10.0, 10.0)
                            })
                        }
                        _ => [0.0; 2],
                    };
                    row.extend(velocity.map(|value| value as f32));
                }
            }
        }
        let quality = (confidence[5] + confidence[6] + confidence[11] + confidence[12]) / 4.0;
        row.push(quality as f32);
        output.push(row);
        previous = Some(frame);
    }
    Ok(output)
}

struct FramePose {
    seen: [bool; JOINTS],
    hip: Point,
    hip_seen: bool,
    shoulder: Point,
    shoulder_seen: bool,
    torso_length: f64,
    torso_scale: f64,
    relative: [Point; JOINTS],
}

impl FramePose {
    fn new(points: &[Point], scores: &[f64], min_conf: f64, image_height: f64) -> Self {
        let seen = std::array::from_fn(|joint| scores[joint] >= min_conf);
        let (hip, hip_seen) = centre(points, &seen, HIPS);
        let (shoulder, shoulder_seen) = centre(points, &seen, SHOULDERS);
        let torso_length = (shoulder[0] - hip[0]).hypot(shoulder[1] - hip[1]);
        let minimum_scale = 0.05 * image_height;
        let torso_scale = if minimum_scale.is_nan() || torso_length < minimum_scale {
            minimum_scale
        } else {
            torso_length
        };
        let relative = std::array::from_fn(|joint| {
            if hip_seen && seen[joint] {
                std::array::from_fn(|axis| {
                    ((points[joint][axis] - hip[axis]) / torso_scale).clamp(-5.0, 5.0)
                })
            } else {
                [0.0; 2]
            }
        });
        Self {
            seen,
            hip,
            hip_seen,
            shoulder,
            shoulder_seen,
            torso_length,
            torso_scale,
            relative,
        }
    }

    fn has_joint(&self, joint: usize) -> bool {
        self.hip_seen && self.seen[joint]
    }

    fn signals(
        &self,
        points: &[Point],
        previous: Option<&Self>,
        height: f64,
        fps: f64,
    ) -> [f64; 7] {
        let mut signals = [0.0; 7];
        if self.hip_seen {
            signals[0] = 1.0 - self.hip[1] / height;
            if let Some(prior) = previous.filter(|prior| prior.hip_seen) {
                signals[1] = (-(self.hip[1] - prior.hip[1]) * fps / height).clamp(-5.0, 5.0);
            }
        }

        if self.hip_seen && self.shoulder_seen {
            if self.torso_length > 1e-6 {
                signals[2] = (self.shoulder[0] - self.hip[0]) / self.torso_length;
                signals[3] = -(self.shoulder[1] - self.hip[1]) / self.torso_length;
            }
            signals[6] = (self.hip[1] - self.shoulder[1]) / self.torso_scale;
        }

        let [width, box_height] = bounding_box(points, &self.seen);
        if box_height > 1e-6 {
            signals[4] = (width / box_height).clamp(0.0, 5.0);
        }
        signals[5] = box_height / height;
        signals
    }
}

fn centre(points: &[Point], seen: &[bool; JOINTS], [left, right]: [usize; 2]) -> (Point, bool) {
    let left_weight = u8::from(seen[left]);
    let right_weight = u8::from(seen[right]);
    let count = left_weight + right_weight;
    let position = std::array::from_fn(|axis| {
        (points[left][axis] * f64::from(left_weight)
            + points[right][axis] * f64::from(right_weight))
            / f64::from(count.max(1))
    });
    (position, count > 0)
}

fn bounding_box(points: &[Point], seen: &[bool; JOINTS]) -> Point {
    if seen.iter().filter(|&&visible| visible).count() < 3 {
        return [0.0; 2];
    }
    std::array::from_fn(|axis| {
        let (min, max) = points
            .iter()
            .zip(seen)
            .filter(|(_, visible)| **visible)
            .fold((f64::NAN, f64::NAN), |(min, max), (point, _)| {
                (min.min(point[axis]), max.max(point[axis]))
            });
        max - min
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variants_keep_the_same_signals_and_quality() {
        let mut standing = vec![[320.0, 320.0]; JOINTS];
        standing[5] = [300.0, 200.0];
        standing[6] = [340.0, 200.0];
        standing[11] = [305.0, 300.0];
        standing[12] = [335.0, 300.0];
        let frame = |version| {
            build_features(
                &[standing.clone()],
                &[vec![1.0; JOINTS]],
                480.0,
                15.0,
                0.3,
                version,
            )
            .unwrap()
        };
        let a = frame(FeatureVersion::A);
        assert_eq!(a[0].len(), 8);
        assert_eq!(a[0][0], 0.375);
        assert_eq!(a[0][3], 1.0);
        for (version, width) in [(FeatureVersion::B, 34), (FeatureVersion::C, 76)] {
            let result = frame(version);
            assert_eq!(result[0].len(), width);
            assert_eq!(result[0][..7], a[0][..7]);
            assert_eq!(result[0][width - 1], 1.0);
        }
    }

    #[test]
    fn version_c_reports_normalized_velocity_only_between_visible_joints() {
        let mut points = vec![vec![[0.0, 100.0]; JOINTS]; 4];
        points[1][0] = [24.0, 100.0];
        points[2][0] = [50.0, 100.0];
        points[3][0] = [70.0, 100.0];
        let mut scores = vec![vec![1.0; JOINTS]; 4];
        scores[2][0] = 0.1;
        let features =
            build_features(&points, &scores, 480.0, 5.0, 0.3, FeatureVersion::C).unwrap();
        assert_eq!(features[1][41], 5.0);
        assert_eq!(features[2][7], 0.0);
        assert_eq!(features[2][41], 0.0);
        assert_eq!(features[3][41], 0.0);
    }
}
