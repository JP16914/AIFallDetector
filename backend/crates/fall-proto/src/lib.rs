//! Wire contracts shared by the fall detection runtime and its clients.

/// Elapsed seconds in a scripted replay, independent of the live detector.
pub const POTENTIAL_AT: u32 = 2;
pub const CONFIRM_AT: u32 = 5;
pub const RECOVER_AT: u32 = 25;
pub const ESCALATE_AT: u32 = CONFIRM_AT + 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scenario {
    Fall,
    Recovery,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Normal,
    PotentialFall,
    Confirmed,
    Recovered,
    Escalated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Simulation {
    pub scenario: Scenario,
    pub second: u32,
    pub phase: Phase,
    pub playing: bool,
}

impl Scenario {
    pub fn slug(self) -> &'static str {
        match self {
            Self::Fall => "fall",
            Self::Recovery => "recovery",
        }
    }

    fn outcome(self) -> (u32, Phase) {
        match self {
            Self::Fall => (ESCALATE_AT, Phase::Escalated),
            Self::Recovery => (RECOVER_AT, Phase::Recovered),
        }
    }

    pub fn stages(self) -> [(u32, Phase); 4] {
        [
            (0, Phase::Normal),
            (POTENTIAL_AT, Phase::PotentialFall),
            (CONFIRM_AT, Phase::Confirmed),
            self.outcome(),
        ]
    }

    pub fn end(self) -> u32 {
        self.outcome().0
    }

    pub fn at(self, second: u32, play: bool) -> Option<Simulation> {
        if second > self.end() {
            return None;
        }
        let (_, phase) = self
            .stages()
            .into_iter()
            .rfind(|&(start, _)| start <= second)?;
        Some(Simulation {
            scenario: self,
            second,
            phase,
            playing: play && second < self.end(),
        })
    }
}

impl Simulation {
    pub fn url(self, second: u32, playing: bool) -> String {
        format!(
            "/simulator?scenario={}&second={second}&play={playing}",
            self.scenario.slug()
        )
    }
}
