//! Escalation state machine. The caller supplies every timestamp in seconds.

/// Classes the temporal model is trained on, plus `Unknown` when nobody is clearly visible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    Unknown,
    Other,
    Fall,
    Fallen,
}

impl Label {
    fn is_down(self) -> bool {
        matches!(self, Self::Fall | Self::Fallen)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Normal,
    PotentialFall,
    FallConfirmed,
    Escalated,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transition {
    pub from: State,
    pub to: State,
    pub at: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct MonitorOptions {
    /// Time observed down before a potential fall is confirmed.
    pub confirm_s: f64,
    /// Time from confirmation to escalation.
    pub escalate_s: f64,
    /// Time observed upright before any alert state resets.
    pub recover_s: f64,
    /// A potential fall is dropped once nobody has been seen down for this long.
    pub give_up_s: f64,
}

impl Default for MonitorOptions {
    fn default() -> Self {
        Self {
            confirm_s: 3.0,
            escalate_s: 60.0,
            recover_s: 2.0,
            give_up_s: 10.0,
        }
    }
}

/// Longest gap between two observations that still counts as continuous evidence.
const MAX_STEP_S: f64 = 0.5;

/// Only a sudden fall leaves `Normal`, so lying down to sleep raises nothing. After
/// confirmation only sustained upright evidence stops the countdown: losing sight of
/// the person, or the camera, still escalates.
#[derive(Debug)]
pub struct Monitor {
    options: MonitorOptions,
    state: State,
    since: f64,
    last: Option<(f64, Label)>,
    last_down: f64,
    down_s: f64,
    upright_s: f64,
}

impl Monitor {
    pub fn new(options: MonitorOptions) -> Self {
        Self {
            options,
            state: State::Normal,
            since: 0.0,
            last: None,
            last_down: 0.0,
            down_s: 0.0,
            upright_s: 0.0,
        }
    }

    /// Continue a countdown that began before a restart. `confirmed_at` may be negative.
    pub fn resume(options: MonitorOptions, confirmed_at: f64) -> Self {
        Self {
            state: State::FallConfirmed,
            since: confirmed_at,
            ..Self::new(options)
        }
    }

    pub fn state(&self) -> State {
        self.state
    }

    /// Seconds since the fall was confirmed, while the countdown is running.
    pub fn countdown(&self, now: f64) -> Option<f64> {
        (self.state == State::FallConfirmed).then(|| (now - self.since).max(0.0))
    }

    /// Call with `Label::Unknown` when no frame arrives, so the countdown keeps running.
    pub fn observe(&mut self, now: f64, label: Label) -> Option<Transition> {
        let (before, previous) = self.last.unwrap_or((now, Label::Unknown));
        let now = now.max(before);
        let step = (now - before).min(MAX_STEP_S);
        self.last = Some((now, label));
        if label.is_down() {
            self.last_down = now;
            self.upright_s = 0.0;
            if previous.is_down() {
                self.down_s += step;
            }
        } else if label == Label::Other {
            self.down_s = 0.0;
            if previous == Label::Other {
                self.upright_s += step;
            }
        }

        // Summing frame intervals must not push a threshold one frame late.
        let reached = |elapsed: f64, limit: f64| elapsed >= limit - 1e-9;
        let options = self.options;
        let upright = reached(self.upright_s, options.recover_s);
        let next = match self.state {
            State::Normal if label == Label::Fall => State::PotentialFall,
            State::PotentialFall if reached(self.down_s, options.confirm_s) => State::FallConfirmed,
            State::PotentialFall if upright || reached(now - self.last_down, options.give_up_s) => {
                State::Normal
            }
            State::FallConfirmed | State::Escalated if upright => State::Normal,
            State::FallConfirmed if reached(now - self.since, options.escalate_s) => {
                State::Escalated
            }
            _ => return None,
        };
        let transition = Transition {
            from: self.state,
            to: next,
            at: now,
        };
        self.state = next;
        self.since = now;
        self.down_s = 0.0;
        self.upright_s = 0.0;
        Some(transition)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Replay `(label, seconds)` segments at 10 Hz and return each `(state, time)` reached.
    fn replay(monitor: &mut Monitor, segments: &[(Label, f64)]) -> Vec<(State, f64)> {
        let mut tick = 0;
        let mut reached = Vec::new();
        for &(label, seconds) in segments {
            for _ in 0..(seconds * 10.0).round() as u32 {
                let now = f64::from(tick) / 10.0;
                reached.extend(monitor.observe(now, label).map(|step| (step.to, step.at)));
                tick += 1;
            }
        }
        reached
    }

    fn states(segments: &[(Label, f64)]) -> Vec<(State, f64)> {
        replay(&mut Monitor::new(MonitorOptions::default()), segments)
    }

    #[test]
    fn unresponsive_fall_escalates_once_a_minute_after_confirmation() {
        assert_eq!(
            states(&[
                (Label::Other, 2.0),
                (Label::Fall, 1.0),
                (Label::Fallen, 120.0)
            ]),
            [
                (State::PotentialFall, 2.0),
                (State::FallConfirmed, 5.0),
                (State::Escalated, 65.0)
            ]
        );
    }

    #[test]
    fn lying_down_without_a_sudden_drop_stays_normal() {
        assert_eq!(states(&[(Label::Other, 2.0), (Label::Fallen, 600.0)]), []);
    }

    #[test]
    fn standing_up_cancels_the_countdown_but_a_flicker_does_not() {
        let fall = [(Label::Fall, 1.0), (Label::Fallen, 10.0)];
        let flicker = [(Label::Other, 1.0), (Label::Fallen, 60.0)];
        let escalated = states(&[fall.as_slice(), &flicker].concat());
        assert_eq!(escalated.last(), Some(&(State::Escalated, 63.0)));

        let recovered = states(&[fall.as_slice(), &[(Label::Other, 120.0)]].concat());
        assert_eq!(recovered.last(), Some(&(State::Normal, 13.0)));
    }

    #[test]
    fn losing_sight_of_a_confirmed_fall_still_escalates() {
        let reached = states(&[(Label::Fall, 4.0), (Label::Unknown, 70.0)]);
        assert_eq!(reached.last(), Some(&(State::Escalated, 63.0)));
    }

    #[test]
    fn an_unconfirmed_fall_is_dropped_when_nobody_is_seen_down() {
        assert_eq!(
            states(&[(Label::Fall, 0.5), (Label::Unknown, 60.0)]),
            [(State::PotentialFall, 0.0), (State::Normal, 10.4)]
        );
    }

    #[test]
    fn standing_up_after_escalation_rearms_the_monitor() {
        let reached = states(&[
            (Label::Fall, 70.0),
            (Label::Other, 5.0),
            (Label::Fall, 70.0),
        ]);
        let escalations = reached.iter().filter(|(to, _)| *to == State::Escalated);
        assert_eq!(escalations.count(), 2);
    }

    #[test]
    fn a_resumed_countdown_keeps_its_original_deadline() {
        let mut monitor = Monitor::resume(MonitorOptions::default(), -50.0);
        assert_eq!(monitor.countdown(0.0), Some(50.0));
        let reached = replay(&mut monitor, &[(Label::Unknown, 20.0)]);
        assert_eq!(reached, [(State::Escalated, 10.0)]);
    }

    #[test]
    fn a_stalled_or_backwards_clock_is_not_evidence() {
        let mut monitor = Monitor::new(MonitorOptions::default());
        monitor.observe(10.0, Label::Fall);
        assert_eq!(monitor.observe(500.0, Label::Fallen), None);
        assert_eq!(monitor.observe(400.0, Label::Fallen), None);
        assert_eq!(monitor.state(), State::PotentialFall);
    }
}
