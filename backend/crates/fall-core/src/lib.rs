//! Pure fall detection logic: resampling, features, classification and escalation.

#![forbid(unsafe_code)]

pub mod classifier;
pub mod features;
pub mod monitor;
pub mod pipeline;
pub mod resample;

use std::fmt;

pub type Point = [f64; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputError {
    EmptyClip,
    Shape,
    Grid,
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::EmptyClip => "empty clip",
            Self::Shape => "inconsistent keypoint, score, timestamp or label shape",
            Self::Grid => "invalid output time grid",
        })
    }
}

impl std::error::Error for InputError {}
