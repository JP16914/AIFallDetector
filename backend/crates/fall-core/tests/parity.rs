//! The Rust resampler and features must reproduce the Python reference.
//! Regenerate the vectors with `python scripts/export_golden.py` in `ml/`.

use fall_core::{
    features::{FeatureVersion, build_features},
    resample::{ResampleOptions, resample_clip},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    name: String,
    img_h: f64,
    input: Clip,
    resampled: Clip,
    features: Features,
}

/// Missing coordinates are stored as null.
#[derive(Deserialize)]
struct Clip {
    t: Vec<f64>,
    kpts: Vec<Vec<[Option<f64>; 2]>>,
    scores: Vec<Vec<f64>>,
    labels: Vec<i64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "UPPERCASE")]
struct Features {
    a: Vec<Vec<f32>>,
    b: Vec<Vec<f32>>,
    c: Vec<Vec<f32>>,
}

impl Clip {
    fn points(&self) -> Vec<Vec<[f64; 2]>> {
        let point = |p: &[Option<f64>; 2]| p.map(|value| value.unwrap_or(f64::NAN));
        self.kpts
            .iter()
            .map(|row| row.iter().map(point).collect())
            .collect()
    }
}

fn assert_close(
    what: &str,
    actual: impl IntoIterator<Item = f64>,
    expected: impl IntoIterator<Item = f64>,
    tolerance: f64,
) {
    let actual: Vec<f64> = actual.into_iter().collect();
    let expected: Vec<f64> = expected.into_iter().collect();
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (index, (a, e)) in actual.iter().zip(&expected).enumerate() {
        assert!((a - e).abs() <= tolerance, "{what}[{index}]: {a} != {e}");
    }
}

#[test]
fn rust_matches_the_python_reference() {
    let cases: Vec<Case> = serde_json::from_str(include_str!("golden/parity.json")).unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = &case.name;
        let expected = &case.resampled;
        let options = ResampleOptions::default();
        let clip = resample_clip(
            &case.input.t,
            &case.input.points(),
            &case.input.scores,
            Some(&case.input.labels),
            options,
        )
        .unwrap();
        assert_eq!(clip.labels.as_ref(), Some(&expected.labels), "{name}");
        assert_close(
            &format!("{name} times"),
            clip.times.iter().copied(),
            expected.t.iter().copied(),
            1e-12,
        );
        assert_close(
            &format!("{name} keypoints"),
            clip.keypoints.iter().flatten().flatten().copied(),
            expected.points().into_iter().flatten().flatten(),
            1e-9,
        );
        assert_close(
            &format!("{name} scores"),
            clip.scores.iter().flatten().copied(),
            expected.scores.iter().flatten().copied(),
            1e-12,
        );
        for (version, reference) in [
            (FeatureVersion::A, &case.features.a),
            (FeatureVersion::B, &case.features.b),
            (FeatureVersion::C, &case.features.c),
        ] {
            let rows = build_features(
                &clip.keypoints,
                &clip.scores,
                case.img_h,
                options.fps,
                options.min_conf,
                version,
            )
            .unwrap();
            assert!(rows.iter().all(|row| row.len() == version.width()));
            assert_close(
                &format!("{name} features {version:?}"),
                rows.iter().flatten().map(|&value| f64::from(value)),
                reference.iter().flatten().map(|&value| f64::from(value)),
                1e-6,
            );
        }
    }
}
