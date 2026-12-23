//! Server-rendered dashboard. Every simulator control is a GET link.

use fall_proto::{CONFIRM_AT, ESCALATE_AT, POTENTIAL_AT, Phase, Scenario, Simulation};
use std::fmt::Write;

pub const CSS: &str = include_str!("dashboard.css");

const WINDOW: u32 = ESCALATE_AT - CONFIRM_AT;

pub fn render(simulation: Option<Simulation>) -> String {
    let mut html = String::from(
        r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light">
  <title>AI Fall Detector</title>
  <link rel="stylesheet" href="/dashboard.css">
</head>
<body>
  <header class="masthead"><div class="wrap">
    <h1><svg class="logo" viewBox="0 0 36 36" aria-hidden="true">
      <rect width="36" height="36" rx="10"/>
      <path d="M8 14V9h5m10 0h5v5M8 22v5h5m10 0h5v-5M6 18h8l3-6 3 12 3-6h7"/>
    </svg>AI Fall Detector</h1>"#,
    );
    let (monitor, simulator_tab) = if simulation.is_some() {
        ("false", "page")
    } else {
        ("page", "false")
    };
    write!(html, r#"<nav class="tabs" aria-label="Dashboard">
      <a href="/" aria-current="{monitor}"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="2" y="4" width="20" height="14" rx="2"/><path d="M8 21h8m-4-3v3"/></svg>Monitor</a>
      <a href="/simulator" aria-current="{simulator_tab}"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M10 8v8l6-4z"/></svg>Simulator</a>
    </nav>
    <span class="notice"><svg viewBox="0 0 24 24" aria-hidden="true">
      <path d="M3 3l18 18M6 6.2C3.8 9 6 13 3 17h14M9 3.7A6 6 0 0 1 18 9q0 3 .8 5M10 21h4"/>
    </svg>No alerts are sent</span>"#,
    ).unwrap();
    html.push_str(
        r#"</div></header><main class="wrap monitor-grid"><section class="panel viewer">"#,
    );
    match simulation {
        Some(sim) => simulator(&mut html, sim),
        None => html.push_str(OFFLINE),
    }
    html.push_str(
        r#"</section>
      <section class="panel verification">
        <h2><svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M12 2 3.5 5v6c0 5 4 9 8.5 11 4.5-2 8.5-6 8.5-11V5zM8.5 12l2.5 2.5 5-5"/>
        </svg>Alert verification</h2>"#,
    );
    match simulation {
        Some(sim) => verification(&mut html, sim),
        None => html.push_str(STANDBY),
    }
    html.push_str(
        r#"</section>
      <section class="panel activity">
        <h2><svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M2 12h5l3-9 4 18 3-9h5"/>
        </svg>Incident activity</h2>"#,
    );
    match simulation {
        Some(sim) => activity(&mut html, sim),
        None => html.push_str(r#"<p class="empty"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 14l4-10h10l4 10v6H3zM3 14h5l2 3h4l2-3h5"/></svg>No incidents to display while offline.</p>"#),
    }
    html.push_str("</section></main></body></html>");
    html
}

const OFFLINE: &str = concat!(
    r#"
  <div class="viewer-head">
    <h2><svg viewBox="0 0 24 24" aria-hidden="true">
      <rect x="2" y="5" width="14" height="14" rx="3"/><path d="m16 10 6-3v10l-6-3"/>
    </svg>Camera view</h2>
    <span class="badge">Offline</span>
  </div>
  <div class="viewport offline">
    <div class="message">
      <div class="lens" aria-hidden="true">"#,
    include_str!("camera.svg"),
    r#"</div>
      <h3>Camera offline</h3>
      <p>Try a simulated fall or recovery without a camera.</p>
      <a class="primary" href="/simulator">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 4v16l13-8z"/></svg>
        Open simulator
      </a>
    </div>
  </div>"#
);

const STANDBY: &str = r#"
  <div class="summary">
    <div class="dial"><svg viewBox="0 0 24 24" aria-hidden="true">
      <circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>
    </svg></div>
    <div><h3>Standby</h3><p>Verification is paused while the camera is offline.</p></div>
  </div>
  <h3 class="eyebrow">How it works</h3>
  <ol class="stages guide">
    <li><strong>Potential fall</strong><p>A change in posture starts a check.</p></li>
    <li><strong>Fall confirmed</strong><p>A 60-second recovery window opens.</p></li>
    <li><strong>Recovery or escalation</strong><p>Standing up in time stops escalation.</p></li>
  </ol>"#;

fn href(sim: Simulation, second: u32, playing: bool) -> String {
    // The protocol URL contains only fixed paths, enum slugs, numbers and booleans.
    sim.url(second, playing).replace('&', "&amp;")
}

fn clock(second: u32) -> String {
    format!("{:02}:{:02}", second / 60, second % 60)
}

fn simulator(html: &mut String, sim: Simulation) {
    html.push_str(
        r#"<div class="viewer-head">
        <h2><svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5M10 8l6 4-6 4z"/>
        </svg>Simulator</h2>
        <nav class="scenarios" aria-label="Scenario">"#,
    );
    for (scenario, name) in [(Scenario::Fall, "Fall"), (Scenario::Recovery, "Recovery")] {
        let current = scenario == sim.scenario;
        let url = href(Simulation { scenario, ..sim }, 0, false);
        write!(
            html,
            r#"<a href="{url}" aria-current="{current}">{name}</a>"#
        )
        .unwrap();
    }
    let (pose, drawing) = match sim.phase {
        Phase::Normal | Phase::Recovered => ("Standing", STANDING),
        Phase::PotentialFall => ("Falling", FALLING),
        Phase::Confirmed | Phase::Escalated => ("Horizontal", HORIZONTAL),
    };
    let playback = if sim.second == sim.scenario.end() {
        "Complete"
    } else if sim.playing {
        "Playing"
    } else {
        "Paused"
    };
    write!(html, r#"</nav></div>
      <div class="viewport scene {}">
        <div class="overlay"><span class="badge">{pose}</span><span>{playback}</span></div>
        <svg class="diagram" viewBox="0 0 480 400" role="img" aria-label="{pose} pose diagram">
          <defs>
            <marker id="joint" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" refX="6" refY="6">
              <circle cx="6" cy="6" r="4" fill="white"/>
            </marker>
          </defs>
          {drawing}
        </svg>
      </div>"#, tone(sim.phase)).unwrap();
    controls(html, sim);
}

fn controls(html: &mut String, sim: Simulation) {
    let now = sim.second;
    let end = sim.scenario.end();
    let (action, icon, url) = if now == end {
        ("Replay", "M7 4v16l13-8z", href(sim, 0, true))
    } else if sim.playing {
        ("Pause", "M6 5h4v14H6zM14 5h4v14h-4z", href(sim, now, false))
    } else {
        ("Play", "M7 4v16l13-8z", href(sim, now, true))
    };
    write!(
        html,
        r#"<nav class="controls" aria-label="Playback">
        <a class="reset" href="{}" aria-label="Reset" title="Reset">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M3 11a9 9 0 1 1 2 7M3 5v6h6"/>
          </svg>
        </a>"#,
        href(sim, 0, false)
    )
    .unwrap();
    step(html, sim, now.checked_sub(1), "−1s", "Back one second");
    write!(
        html,
        r#"<a class="primary" href="{url}">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="{icon}"/></svg>
          {action}
        </a>"#
    )
    .unwrap();
    step(
        html,
        sim,
        (now < end).then_some(now + 1),
        "+1s",
        "Forward one second",
    );
    write!(html, r#"<div class="time">
          <span>{}</span><progress aria-label="Simulation time" max="{end}" value="{now}" aria-valuetext="{now} of {end} seconds"></progress>{}
        </div>
      </nav>"#, clock(now), clock(end)).unwrap();
}

fn step(html: &mut String, sim: Simulation, second: Option<u32>, text: &str, label: &str) {
    if let Some(second) = second {
        write!(
            html,
            r#"<a href="{}" aria-label="{label}">{text}</a>"#,
            href(sim, second, false)
        )
        .unwrap();
    } else {
        write!(html, r#"<span aria-disabled="true">{text}</span>"#).unwrap();
    }
}

fn tone(phase: Phase) -> &'static str {
    match phase {
        Phase::Normal | Phase::Recovered => "safe",
        Phase::PotentialFall => "warning",
        Phase::Confirmed | Phase::Escalated => "alert",
    }
}

fn label(phase: Phase) -> &'static str {
    match phase {
        Phase::Normal => "Normal",
        Phase::PotentialFall => "Potential fall",
        Phase::Confirmed => "Fall confirmed",
        Phase::Recovered => "Recovered",
        Phase::Escalated => "Would escalate",
    }
}

fn verification(html: &mut String, sim: Simulation) {
    let phase = sim.phase;
    let detail = match phase {
        Phase::Normal => "Watching for a change in posture.",
        Phase::PotentialFall => "Checking whether the fall persists.",
        Phase::Confirmed => "Time left to recover before escalation.",
        Phase::Recovered => "Upright again. The countdown stopped.",
        Phase::Escalated => "Recovery window closed. No alert was sent.",
    };
    write!(
        html,
        r#"<div class="summary {}"><div class="dial">"#,
        tone(phase)
    )
    .unwrap();
    if matches!(phase, Phase::PotentialFall | Phase::Confirmed) {
        // Recovery ends the scenario early, but doesn't shorten the verification window.
        let (deadline, duration) = if phase == Phase::Confirmed {
            (ESCALATE_AT, WINDOW)
        } else {
            (CONFIRM_AT, CONFIRM_AT - POTENTIAL_AT)
        };
        let left = deadline.saturating_sub(sim.second);
        write!(html, r#"<svg class="ring" viewBox="0 0 100 100" aria-hidden="true">
            <circle cx="50" cy="50" r="47" pathLength="{duration}" stroke-dasharray="{left} {duration}"/>
          </svg><span>{left}s</span>"#).unwrap();
    } else {
        let path = if phase == Phase::Escalated {
            "M12 5v9m0 4v1"
        } else {
            "m5 12 5 5L19 7"
        };
        write!(
            html,
            r#"<svg viewBox="0 0 24 24" aria-hidden="true"><path d="{path}"/></svg>"#
        )
        .unwrap();
    }
    write!(
        html,
        r#"</div><div><h3>{}</h3><p>{detail}</p></div></div>
      <h3 class="eyebrow">Jump to stage</h3>
      <ol class="stages">"#,
        label(phase)
    )
    .unwrap();
    for (second, stage) in sim.scenario.stages() {
        let state = if second <= sim.second {
            tone(stage)
        } else {
            "upcoming"
        };
        let current = if phase == stage { "step" } else { "false" };
        write!(
            html,
            r#"<li class="{state}">
          <a href="{}" aria-current="{current}">
            {}<span>{}</span>
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m9 6 6 6-6 6"/></svg>
          </a>
        </li>"#,
            href(sim, second, false),
            label(stage),
            clock(second)
        )
        .unwrap();
    }
    html.push_str("</ol>");
}

fn activity(html: &mut String, sim: Simulation) {
    html.push_str(r#"<ol aria-label="Simulated events, newest first">"#);
    for (second, phase) in sim.scenario.stages().into_iter().rev() {
        if second > sim.second {
            continue;
        }
        let event = match phase {
            Phase::Normal => "Simulation started in a standing pose.",
            Phase::PotentialFall => "The pose shifted from standing to falling.",
            Phase::Confirmed => "Horizontal pose confirmed. The 60-second recovery window opened.",
            Phase::Recovered => "Standing resumed before the deadline. Escalation canceled.",
            Phase::Escalated => "No recovery within 60 seconds. No alert was sent.",
        };
        write!(
            html,
            r#"<li class="{}"><span>{}</span><strong>{}</strong><p>{event}</p></li>"#,
            tone(phase),
            clock(second),
            label(phase)
        )
        .unwrap();
    }
    html.push_str("</ol>");
}

// Each pose layers a silhouette, a joint network and a tracking frame.
const STANDING: &str = r#"
  <ellipse class="shadow" cx="240" cy="353" rx="87" ry="6"/>
  <path class="frame" d="M181 44h-22v22m140-22h22v22M159 344v22h22m118 0h22v-22"/>
  <g class="body">
    <ellipse cx="240" cy="84" rx="20" ry="24"/>
    <path d="M230 104v8l-26 7q-8 2-11 15l-13 51-9 57q1 11 12 7l17-60 13-36 2 34-12 40
      1 51-8 57-10 13q-1 7 23 4l15-65 16-52 6 51 14 66q27 3 23-5l-10-12-3-57 7-51-12-40 2-34
      12 36 17 59q12 6 13-5l-9-58-13-51q-3-13-11-15l-26-7v-8"/>
  </g>
  <g class="bones">
    <path d="M240 84v45l-32 1-15 56-14 50M240 129l32 1 15 56 14 50"/>
    <path d="M208 130l12 91h40l12-91M220 221l-5 61-10 57M260 221v61l6 57"/>
  </g>"#;

const FALLING: &str = r#"
  <ellipse class="shadow" cx="211" cy="352" rx="135" ry="6"/>
  <path class="frame" d="M79 93H57v22m344-22h22v22M57 344v22h22m322 0h22v-22"/>
  <g class="body">
    <ellipse cx="334" cy="137" rx="20" ry="24" transform="rotate(51 334 137)"/>
    <path d="M311 143l-13 10-16-15-75 7-51-28q-15-5-12 7l57 42 54-4-58 38-56 33-57 2-9-8
      q-11 1 3 29l74 3 48-19 19 14-17 39-61 40-4 16 22 1 67-39 29-67 54-41 17 56 71 11
      q14-1 8-12l-57-15-16-54-16-21 10-11"/>
  </g>
  <g class="bones">
    <path d="M334 137l-33 33-23-19-71 5-49-30M301 170l20 24 17 57 55 10"/>
    <path d="M278 151l-72 65 32 25 83-47M206 216l-58 30-61 1M238 241l-24 60-61 39"/>
  </g>"#;

const HORIZONTAL: &str = r#"
  <ellipse class="shadow" cx="243" cy="345" rx="182" ry="7"/>
  <path class="frame" d="M72 176H50v22m358-22h22v22M50 342v22h22m336 0h22v-22"/>
  <g class="body">
    <ellipse cx="371" cy="291" rx="24" ry="20"/>
    <path d="M350 282l-16-2 24-45 50 4q10-4 1-14l-61-11-37 43-78 5-75-41q-11-5-19 3l-61 48
      -10-9q-10-1 3 32l80-45 57 43-62-1-65 17-10-11q-12 2-3 32l81-9 75 1 67-4-28 11-63-4
      q-18 5-4 14l72 9 61-21 8-25 14-1"/>
  </g>
  <g class="bones">
    <path d="M371 291l-51 1-2-22 35-45 47 6M320 292l1 25-55 21-62-5"/>
    <path d="M318 270l-94 8-3 29 100 10M224 278l-75-43-68 48M221 307l-71-1-68 14"/>
  </g>"#;
