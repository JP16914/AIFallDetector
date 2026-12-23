use std::io;
use std::net::Ipv4Addr;
use tokio::net::TcpListener;

#[tokio::main]
async fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Usage: fall-server [--port 0-65535]",
        )
    };
    let port: u16 = match args.as_slice() {
        [] => 8080,
        [flag, value] if flag == "--port" => value.parse().map_err(|_| usage())?,
        _ => return Err(usage()),
    };
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).await?;
    println!("Listening on http://{}", listener.local_addr()?);
    axum::serve(listener, fall_server::dashboard()).await
}
