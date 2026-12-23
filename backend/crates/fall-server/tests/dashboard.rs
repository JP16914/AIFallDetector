use std::{
    io::{self, BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::Duration,
};

const TIMEOUT: Duration = Duration::from_secs(5);
const SCENARIOS: [(&str, u32, &str); 2] =
    [("fall", 65, "escalated"), ("recovery", 25, "recovered")];

struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    fn start() -> Self {
        let mut server = Self {
            child: Command::new(env!("CARGO_BIN_EXE_fall-server"))
                .args(["--port", "0"])
                .stdout(Stdio::piped())
                .spawn()
                .expect("start fall-server"),
            port: 0,
        };
        let mut stdout = BufReader::new(server.child.stdout.take().unwrap());
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            if let Some(Ok(line)) = stdout.by_ref().lines().next() {
                let _ = tx.send(line);
            }
            let _ = io::copy(&mut stdout, &mut io::sink());
        });
        let line = rx.recv_timeout(TIMEOUT).expect("server startup message");
        server.port = line
            .strip_prefix("Listening on http://127.0.0.1:")
            .expect("loopback server address")
            .parse()
            .expect("server port");
        server
    }

    fn get(&self, path: &str, expected: u16) -> Response {
        let addr = SocketAddr::from(([127, 0, 0, 1], self.port));
        let mut stream = TcpStream::connect_timeout(&addr, TIMEOUT).unwrap();
        stream.set_read_timeout(Some(TIMEOUT)).unwrap();
        stream.set_write_timeout(Some(TIMEOUT)).unwrap();
        write!(
            stream,
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut raw = String::new();
        stream.read_to_string(&mut raw).unwrap();
        let (headers, body) = raw.split_once("\r\n\r\n").expect("HTTP response");
        let status = headers.split_whitespace().nth(1).unwrap();
        assert_eq!(status, expected.to_string(), "GET {path}");
        Response {
            headers: headers.into(),
            body: body.into(),
        }
    }

    fn simulation(&self, scenario: &str, second: u32, play: bool) -> Response {
        self.get(
            &format!("/simulator?scenario={scenario}&second={second}&play={play}"),
            200,
        )
    }

    fn advance(&self, scenario: &str, second: u32) -> Response {
        let playing = self.simulation(scenario, second, true);
        let url = playing
            .header("refresh")
            .and_then(|value| value.strip_prefix("1; url="))
            .expect("one-second playback refresh");
        let next = second + 1;
        assert_eq!(
            url,
            format!("/simulator?scenario={scenario}&second={next}&play=true")
        );
        self.get(url, 200)
    }
}

struct Response {
    headers: String,
    body: String,
}

impl Response {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.trim())
    }

    fn phase(&self) -> &str {
        self.header("x-simulation-phase").expect("simulation phase")
    }

    fn shows(&self, fragment: &str) {
        assert!(self.body.contains(fragment), "missing HTML: {fragment}");
    }

    fn links_to(&self, url: &str) {
        self.shows(&format!("href=\"{}\"", url.replace('&', "&amp;")));
    }

    fn playback_link(&self, label: &str, url: &str) {
        let (_, controls) = self
            .body
            .split_once(r#"aria-label="Playback">"#)
            .expect("playback controls");
        let (controls, _) = controls.split_once("</nav>").unwrap();
        let href = format!(r#"href="{}""#, url.replace('&', "&amp;"));
        assert!(
            controls
                .split("</a>")
                .any(|link| link.contains(label) && link.contains(&href)),
            "missing playback control {label} targeting {url}"
        );
    }
}

fn assert_offline_page(page: &Response) {
    page.shows(r#"<html lang="en""#);
    page.shows("<h1");
    page.shows("<main");
    let content_type = page.header("content-type").unwrap();
    assert!(content_type.starts_with("text/html"));
    page.shows("<title>AI Fall Detector</title>");
    page.shows("No alerts are sent");
    page.links_to("/dashboard.css");
    let html = page.body.to_ascii_lowercase();
    for forbidden in [
        "<script",
        "<form",
        "<iframe",
        "tel:",
        "mailto:",
        "javascript:",
        "src=\"http",
        "href=\"http",
        "src=\"//",
        "href=\"//",
        "&second=",
        "&play=",
    ] {
        assert!(
            !html.contains(forbidden),
            "unexpected HTML fragment {forbidden}"
        );
    }
}

#[test]
fn dashboard_is_offline_and_serves_local_assets() {
    let server = Server::start();
    let home = server.get("/", 200);
    let simulator = server.get("/simulator", 200);
    let css = server.get("/dashboard.css", 200);
    for page in [&home, &simulator] {
        assert_offline_page(page);
        assert_eq!(page.header("refresh"), None);
    }
    home.shows(">Offline<");
    home.shows("No incidents to display while offline.");
    home.links_to("/simulator");
    simulator.shows("Simulator</h2>");
    simulator.shows(">Paused<");
    simulator.links_to("/");
    simulator.playback_link("Play", "/simulator?scenario=fall&second=0&play=true");
    simulator.links_to("/simulator?scenario=recovery&second=0&play=false");
    simulator.links_to("/simulator?scenario=fall&second=5&play=false");
    assert_eq!(simulator.phase(), "normal");

    assert!(css.header("content-type").unwrap().starts_with("text/css"));
    assert!(css.body.contains('{') && css.body.contains('}'));
    assert!(!css.body.contains("https://") && !css.body.contains("http://"));
}

#[test]
fn playing_simulator_offers_paused_navigation_and_announces_current_state() {
    let server = Server::start();
    for (scenario, end, _) in SCENARIOS {
        let page = server.simulation(scenario, 6, true);
        assert_offline_page(&page);
        page.shows(r#"aria-label="Scenario""#);
        for (target, _, _) in SCENARIOS {
            page.shows(&format!(
                r#"href="/simulator?scenario={target}&amp;second=0&amp;play=false" aria-current="{}""#,
                target == scenario
            ));
        }
        for (label, second) in [("Back one second", 5), ("Forward one second", 7)] {
            page.playback_link(
                label,
                &format!("/simulator?scenario={scenario}&second={second}&play=false"),
            );
        }
        for second in [0, 2, 5, end] {
            let current = if second == 5 { "step" } else { "false" };
            page.shows(&format!(
                r#"href="/simulator?scenario={scenario}&amp;second={second}&amp;play=false" aria-current="{current}""#
            ));
        }
        page.shows(r#"role="img" aria-label="Horizontal pose diagram""#);
        page.shows(r#"<progress aria-label="Simulation time""#);
        page.shows(&format!(r#"aria-valuetext="6 of {end} seconds""#));
        page.shows(r#"<ol aria-label="Simulated events, newest first""#);
    }
}

#[test]
fn simulator_disables_steps_beyond_scenario_bounds() {
    let server = Server::start();
    for (scenario, end, _) in SCENARIOS {
        let start = server.simulation(scenario, 0, false);
        start.shows(r#"<span aria-disabled="true">−1s</span>"#);
        assert!(!start.body.contains("Back one second"));
        let finish = server.simulation(scenario, end, false);
        finish.shows(r#"<span aria-disabled="true">+1s</span>"#);
        assert!(!finish.body.contains("Forward one second"));
    }
}

#[test]
fn paused_simulations_report_phase_boundaries() {
    let server = Server::start();
    for (scenario, end, final_phase) in SCENARIOS {
        for (second, phase) in [
            (0, "normal"),
            (1, "normal"),
            (2, "potential-fall"),
            (4, "potential-fall"),
            (5, "confirmed"),
            (end - 1, "confirmed"),
            (end, final_phase),
        ] {
            let response = server.simulation(scenario, second, false);
            assert_eq!(response.phase(), phase, "{scenario} at {second}s");
            assert_eq!(response.header("refresh"), None, "{scenario} at {second}s");
        }
    }
    assert_eq!(server.simulation("fall", 25, false).phase(), "confirmed");
}

#[test]
fn countdown_and_step_links_track_the_remaining_recovery_window() {
    let server = Server::start();
    let last = server.simulation("fall", 64, false);
    last.shows("<h3>Fall confirmed</h3>");
    last.shows("<span>1s</span>");
    last.playback_link(
        "Back one second",
        "/simulator?scenario=fall&second=63&play=false",
    );
    last.playback_link(
        "Forward one second",
        "/simulator?scenario=fall&second=65&play=false",
    );
    last.playback_link("Reset", "/simulator?scenario=fall&second=0&play=false");
}

#[test]
fn playback_advances_one_second_and_stops_at_each_endpoint() {
    let server = Server::start();
    for (scenario, end, final_phase) in SCENARIOS {
        let confirmed = server.advance(scenario, 4);
        assert_eq!(confirmed.phase(), "confirmed");
        confirmed.shows("<h3>Fall confirmed</h3>");
        confirmed.shows("<span>60s</span>");
        confirmed.playback_link(
            "Pause",
            &format!("/simulator?scenario={scenario}&second=5&play=false"),
        );

        let finished = server.advance(scenario, end - 1);
        assert_offline_page(&finished);
        assert_eq!(finished.phase(), final_phase);
        assert_eq!(finished.header("refresh"), None);
        finished.shows(">Complete<");
        finished.playback_link(
            "Replay",
            &format!("/simulator?scenario={scenario}&second=0&play=true"),
        );
        if scenario == "fall" {
            finished.shows("<h3>Would escalate</h3>");
            finished.shows("No alert was sent.");
        } else {
            finished.shows("<h3>Recovered</h3>");
            finished.shows("Escalation canceled.");
        }
        assert!(
            finished.body == server.simulation(scenario, end, false).body,
            "{scenario} should end paused"
        );
    }
}

#[test]
fn invalid_queries_and_missing_routes_return_client_errors() {
    let server = Server::start();
    for query in [
        "scenario=fall&second=66",
        "scenario=recovery&second=26",
        "second=-1",
        "second=abc",
        "play=yes",
        "scenario=unknown",
    ] {
        server.get(&format!("/simulator?{query}"), 400);
    }
    server.get("/missing", 404);
}
