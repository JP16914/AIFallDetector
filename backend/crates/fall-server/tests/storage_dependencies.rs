#[test]
fn postgres_driver_and_sqlite_spool_link_in_the_same_binary() {
    let _postgres_options = sqlx::postgres::PgConnectOptions::new();
    let sqlite = rusqlite::Connection::open_in_memory().unwrap();
    let row = sqlite.query_row("SELECT 1", [], |row| row.get::<_, i64>(0));
    assert_eq!(row.unwrap(), 1);
}
