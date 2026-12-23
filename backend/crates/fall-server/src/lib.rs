//! Local dashboard and isolated, stateless scenario playback.

use axum::{
    Router,
    extract::Query,
    http::{HeaderValue, StatusCode, header},
    response::{Html, IntoResponse, Response},
    routing::get,
};
use fall_proto::{Phase, Scenario};
use serde::Deserialize;

pub fn dashboard() -> Router {
    Router::new()
        .route("/", get(|| async { Html(fall_frontend::render(None)) }))
        .route("/dashboard.css", get(stylesheet))
        .route("/simulator", get(simulator))
}

async fn stylesheet() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
        fall_frontend::CSS,
    )
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Playback {
    scenario: Option<String>,
    second: u32,
    play: bool,
}

async fn simulator(Query(query): Query<Playback>) -> Result<Response, (StatusCode, &'static str)> {
    let scenario = match query.scenario.as_deref() {
        None | Some("fall") => Scenario::Fall,
        Some("recovery") => Scenario::Recovery,
        _ => return Err((StatusCode::BAD_REQUEST, "Unknown simulation scenario.")),
    };
    let frame = scenario
        .at(query.second, query.play)
        .ok_or((StatusCode::BAD_REQUEST, "Time outside this scenario."))?;
    let phase = match frame.phase {
        Phase::Normal => "normal",
        Phase::PotentialFall => "potential-fall",
        Phase::Confirmed => "confirmed",
        Phase::Recovered => "recovered",
        Phase::Escalated => "escalated",
    };
    let mut response = Html(fall_frontend::render(Some(frame))).into_response();
    let headers = response.headers_mut();
    headers.insert("x-simulation-phase", HeaderValue::from_static(phase));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if frame.playing {
        let next = frame.url(frame.second + 1, true);
        let refresh = HeaderValue::try_from(format!("1; url={next}"))
            .expect("simulation URLs contain only ASCII slugs, numbers and booleans");
        headers.insert("refresh", refresh);
    }
    Ok(response)
}
