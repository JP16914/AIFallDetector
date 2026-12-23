//! Live path from timestamped poses to labels, telemetry and escalation state.

use crate::{
    InputError, Point,
    classifier::{FallClassifier, WINDOW, torso_angle, torso_seen},
    features::{FeatureVersion, build_features},
    monitor::{Label, Monitor, State, Transition},
    resample::{ResampleOptions, ResampledClip, resample_clip},
};

const SHOULDERS_AND_HIPS: [usize; 4] = [5, 6, 11, 12];
const HIPS: [usize; 2] = [11, 12];
/// Rows over which hip motion is averaged, about a third of a second.
const MOTION_ROWS: usize = 5;
/// Hip motion below this many image heights per second counts as still.
const STILL_SPEED: f64 = 0.05;

#[derive(Clone, Copy, Debug)]
pub struct PipelineOptions {
    pub resample: ResampleOptions,
    pub version: FeatureVersion,
    pub image_height: f64,
}

/// One COCO-17 pose in pixels. Use zero scores when nobody is detected.
#[derive(Clone, Debug)]
pub struct Pose {
    pub time: f64,
    pub keypoints: Vec<Point>,
    pub scores: Vec<f64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Telemetry {
    /// Torso tilt from vertical in degrees.
    pub torso_deg: Option<f32>,
    /// Hip speed in image heights per second. Metres need a calibrated camera.
    pub hip_speed: Option<f64>,
    /// How many of the two shoulders and two hips are near the body's lowest point.
    pub floor_nodes: Option<u8>,
    /// Seconds since the hips last moved.
    pub still_s: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct Update {
    pub label: Label,
    pub state: State,
    pub transition: Option<Transition>,
    pub countdown_s: Option<f64>,
    pub telemetry: Telemetry,
}

pub struct Pipeline<C> {
    options: PipelineOptions,
    classifier: C,
    monitor: Monitor,
    times: Vec<f64>,
    keypoints: Vec<Vec<Point>>,
    scores: Vec<Vec<f64>>,
    still_since: Option<f64>,
}

impl<C: FallClassifier> Pipeline<C> {
    pub fn new(options: PipelineOptions, classifier: C, monitor: Monitor) -> Self {
        Self {
            options,
            classifier,
            monitor,
            times: Vec::new(),
            keypoints: Vec::new(),
            scores: Vec::new(),
            still_since: None,
        }
    }

    /// Process one pose. Uses the training resampler and features, so live rows match
    /// offline rows. While the shoulders or hips are hidden the label is `Unknown`, which
    /// never cancels a countdown. A rejected pose leaves the pipeline unchanged.
    pub fn push(&mut self, pose: Pose) -> Result<Update, InputError> {
        if !pose.time.is_finite() || self.times.last().is_some_and(|&last| pose.time <= last) {
            return Err(InputError::Grid);
        }
        if pose.keypoints.len() != 17 || pose.scores.len() != 17 {
            return Err(InputError::Shape);
        }
        let now = pose.time;
        // Half a second more than the window covers irregular frame spacing.
        let keep_from = now - WINDOW as f64 / self.options.resample.fps - 0.5;
        let expired = self.times.partition_point(|&time| time < keep_from);
        self.times.drain(..expired);
        self.keypoints.drain(..expired);
        self.scores.drain(..expired);
        self.times.push(now);
        self.keypoints.push(pose.keypoints);
        self.scores.push(pose.scores);

        let PipelineOptions {
            resample,
            version,
            image_height,
        } = self.options;
        let clip = resample_clip(&self.times, &self.keypoints, &self.scores, None, resample)?;
        let rows = build_features(
            &clip.keypoints,
            &clip.scores,
            image_height,
            resample.fps,
            resample.min_conf,
            version,
        )?;
        let torso_visible = rows.last().is_some_and(|row| torso_seen(row));
        let label = match rows.len().checked_sub(WINDOW) {
            Some(start) if torso_visible => self.classifier.classify(&rows[start..]),
            _ => Label::Unknown,
        };
        let hip_speed = self.hip_speed(&clip);
        if let Some(speed) = hip_speed {
            self.still_since = (speed < STILL_SPEED).then(|| self.still_since.unwrap_or(now));
        }
        let telemetry = Telemetry {
            torso_deg: rows.last().and_then(|row| torso_angle(row)),
            hip_speed,
            floor_nodes: self.floor_nodes(&clip),
            still_s: self.still_since.map(|since| now - since),
        };
        Ok(self.observe(now, label, telemetry))
    }

    /// Advance the clock when no pose arrives, so a lost camera cannot stop a countdown.
    pub fn tick(&mut self, now: f64) -> Update {
        self.observe(now, Label::Unknown, Telemetry::default())
    }

    fn observe(&mut self, now: f64, label: Label, telemetry: Telemetry) -> Update {
        let transition = self.monitor.observe(now, label);
        Update {
            label,
            state: self.monitor.state(),
            transition,
            countdown_s: self.monitor.countdown(now),
            telemetry,
        }
    }

    fn hip_speed(&self, clip: &ResampledClip) -> Option<f64> {
        let last = clip.keypoints.len() - 1;
        let first = last.checked_sub(MOTION_ROWS)?;
        let centre = |row: usize| {
            let seen = |&joint: &usize| clip.scores[row][joint] >= self.options.resample.min_conf;
            HIPS.iter().all(seen).then(|| {
                let [left, right] = HIPS.map(|joint| clip.keypoints[row][joint]);
                [(left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0]
            })
        };
        let (from, to) = (centre(first)?, centre(last)?);
        let seconds = MOTION_ROWS as f64 / self.options.resample.fps;
        Some((to[0] - from[0]).hypot(to[1] - from[1]) / self.options.image_height / seconds)
    }

    fn floor_nodes(&self, clip: &ResampledClip) -> Option<u8> {
        let (points, scores) = (clip.keypoints.last()?, clip.scores.last()?);
        let seen = |joint: usize| scores[joint] >= self.options.resample.min_conf;
        if !SHOULDERS_AND_HIPS.into_iter().all(seen) {
            return None;
        }
        let centre = |a: usize, b: usize, axis| (points[a][axis] + points[b][axis]) / 2.0;
        let torso = (centre(5, 6, 0) - centre(11, 12, 0))
            .hypot(centre(5, 6, 1) - centre(11, 12, 1))
            .max(0.05 * self.options.image_height);
        let lowest = (0..points.len())
            .filter(|&joint| seen(joint))
            .map(|joint| points[joint][1])
            .fold(f64::MIN, f64::max);
        let near = |&joint: &usize| lowest - points[joint][1] <= 0.5 * torso;
        Some(
            SHOULDERS_AND_HIPS
                .iter()
                .filter(|joint| near(joint))
                .count() as u8,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{classifier::HeuristicFallDetector, monitor::MonitorOptions};

    const HEIGHT: f64 = 480.0;

    fn pipeline() -> Pipeline<HeuristicFallDetector> {
        let options = PipelineOptions {
            resample: ResampleOptions::default(),
            version: FeatureVersion::B,
            image_height: HEIGHT,
        };
        Pipeline::new(
            options,
            HeuristicFallDetector::default(),
            Monitor::new(MonitorOptions::default()),
        )
    }

    /// A stick figure with its hips at `hip_y`, rotated by `tilt` degrees.
    fn pose(time: f64, hip_y: f64, tilt: f64) -> Pose {
        let (sin, cos) = tilt.to_radians().sin_cos();
        let mut offsets = [[0.0, -140.0]; 17];
        offsets[5] = [-20.0, -100.0];
        offsets[6] = [20.0, -100.0];
        offsets[11] = [-15.0, 0.0];
        offsets[12] = [15.0, 0.0];
        offsets[13] = [-15.0, 80.0];
        offsets[14] = [15.0, 80.0];
        offsets[15] = [-15.0, 150.0];
        offsets[16] = [15.0, 150.0];
        let rotate = |[x, y]: Point| [320.0 + x * cos - y * sin, hip_y + x * sin + y * cos];
        Pose {
            time,
            keypoints: offsets.map(rotate).to_vec(),
            scores: vec![0.9; 17],
        }
    }

    /// Stand for 3 s, fall within 0.5 s, then lie still. Times jitter like a USB camera.
    fn falling(frame: u32) -> Pose {
        let time = f64::from(frame) / 20.0 + if frame.is_multiple_of(2) { 0.0 } else { 0.011 };
        let part = ((time - 3.0) / 0.5).clamp(0.0, 1.0);
        pose(time, 250.0 + 180.0 * part, 88.0 * part)
    }

    #[test]
    fn a_synthetic_fall_is_confirmed_and_escalates_even_if_the_camera_stops() {
        let mut live = pipeline();
        let mut reached = Vec::new();
        let mut last = None;
        for frame in 0..200 {
            let update = live.push(falling(frame)).unwrap();
            reached.extend(update.transition);
            last = Some(update);
        }
        let lying = last.unwrap();
        assert_eq!(lying.state, State::FallConfirmed);
        assert_eq!(lying.telemetry.torso_deg.unwrap().round(), 88.0);
        assert_eq!(lying.telemetry.floor_nodes, Some(4));
        assert!(lying.telemetry.hip_speed.unwrap() < 1e-6);
        assert!(lying.telemetry.still_s.unwrap() > 5.0);

        for second in 10..80 {
            reached.extend(live.tick(f64::from(second)).transition);
        }
        let states: Vec<State> = reached.iter().map(|step| step.to).collect();
        assert_eq!(
            states,
            [State::PotentialFall, State::FallConfirmed, State::Escalated]
        );
        assert!((3.0..4.5).contains(&reached[0].at), "{reached:?}");
        let countdown = reached[2].at - reached[1].at;
        assert!((60.0..61.0).contains(&countdown), "{reached:?}");
    }

    fn hide(mut pose: Pose, joints: impl IntoIterator<Item = usize>) -> Pose {
        for joint in joints {
            pose.scores[joint] = 0.0;
        }
        pose
    }

    #[test]
    fn losing_the_face_and_limbs_does_not_change_detection() {
        let torso_only = |frame| hide(falling(frame), (0..5).chain(7..11).chain(13..17));
        let (mut full, mut partial) = (pipeline(), pipeline());
        for frame in 0..200 {
            let expected = full.push(falling(frame)).unwrap();
            let actual = partial.push(torso_only(frame)).unwrap();
            assert_eq!(actual.label, expected.label, "frame {frame}");
            assert_eq!(actual.transition, expected.transition, "frame {frame}");
        }
        assert_eq!(partial.monitor.state(), State::FallConfirmed);
    }

    #[test]
    fn classification_pauses_only_while_the_torso_is_hidden() {
        let mut live = pipeline();
        let labels: Vec<Label> = (0..60)
            .map(|frame| {
                let standing = pose(f64::from(frame) / 15.0, 250.0, 0.0);
                let seen = match frame {
                    40..43 => hide(standing, HIPS),
                    50 => hide(standing, [5, 6]),
                    55 => hide(standing, [5, 11]),
                    _ => standing,
                };
                live.push(seen).unwrap().label
            })
            .collect();
        for (frame, &label) in labels.iter().enumerate().skip(WINDOW) {
            let hidden = matches!(frame, 40..43 | 50);
            let expected = if hidden { Label::Unknown } else { Label::Other };
            assert_eq!(label, expected, "frame {frame}");
        }
    }

    #[test]
    fn hiding_the_person_after_confirmation_keeps_the_countdown() {
        let mut live = pipeline();
        let mut confirmed_at = None;
        let mut escalated_at = None;
        for frame in 0..1600 {
            let person = falling(frame);
            let now = person.time;
            let Some(confirmed) = confirmed_at else {
                let update = live.push(person).unwrap();
                confirmed_at = (update.state == State::FallConfirmed).then_some(now);
                continue;
            };
            let update = live.push(hide(person, 0..17)).unwrap();
            if update.state == State::Escalated {
                escalated_at = Some(now - confirmed);
                break;
            }
            assert_eq!(update.countdown_s, Some(now - confirmed));
            // The newest grid row trails the newest frame by up to a step and a half.
            if now - confirmed > 0.1 {
                assert_eq!(update.label, Label::Unknown);
            }
        }
        assert!((60.0..60.1).contains(&escalated_at.unwrap()));
    }

    #[test]
    fn standing_reports_an_upright_torso_off_the_floor() {
        let mut live = pipeline();
        let updates: Vec<Update> = (0..60)
            .map(|frame| {
                live.push(pose(f64::from(frame) / 15.0, 250.0, 0.0))
                    .unwrap()
            })
            .collect();
        assert_eq!(updates[0].label, Label::Unknown);
        assert_eq!(updates[59].label, Label::Other);
        assert_eq!(updates[59].telemetry.torso_deg, Some(0.0));
        assert_eq!(updates[59].telemetry.floor_nodes, Some(0));
        assert!(updates.iter().all(|update| update.transition.is_none()));
    }

    #[test]
    fn bad_poses_are_rejected_without_disturbing_the_stream() {
        let mut live = pipeline();
        live.push(pose(1.0, 250.0, 0.0)).unwrap();
        assert_eq!(
            live.push(pose(1.0, 250.0, 0.0)).unwrap_err(),
            InputError::Grid
        );
        assert_eq!(
            live.push(pose(f64::NAN, 250.0, 0.0)).unwrap_err(),
            InputError::Grid
        );
        let mut short = pose(1.1, 250.0, 0.0);
        short.scores.pop();
        assert_eq!(live.push(short).unwrap_err(), InputError::Shape);
        assert!(live.push(pose(1.1, 250.0, 0.0)).is_ok());
    }
}
