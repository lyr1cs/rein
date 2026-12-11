//! The devices that may push to this hub, and their tokens.
//!
//! A device is a row of `hub_devices`: an id drawn once, the operator's
//! name for it, and the SHA-256 of its token. The token itself is made by
//! [`add`], returned once, and kept nowhere: not in a table, not in a log
//! line, not in an error. A request is matched to a device by the hash of
//! the token it carries ([`resolve`]), read from the database every time,
//! so a `revoke` in another process counts for the next request.
//!
//! A name is never free again, also after its device was revoked: what a
//! revoked device uploaded stays attributed to that name.

use crate::hub::outbox::in_transaction;
use crate::store::SqliteStore;
use crate::types::error::{ReinError, ReinResult};
use chrono::Utc;
use rusqlite::{Connection, OptionalExtension};
use serde::Serialize;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

/// What every device token starts with.
pub const TOKEN_PREFIX: &str = "rhd_";
/// Random bytes behind a token.
pub const TOKEN_RANDOM_BYTES: usize = 32;
/// Nothing longer than this is looked at as a token.
pub const MAX_TOKEN_BYTES: usize = 512;
/// Longest device name, in bytes.
pub const MAX_NAME_BYTES: usize = 32;

/// `hub_audit.action` of [`add`].
pub const AUDIT_ADD: &str = "add";
/// `hub_audit.action` of [`revoke`].
pub const AUDIT_REVOKE: &str = "revoke";

const NOT_A_HUB: &str = "this database is not a hub (`rein hub server enable` makes it one): \
no device was added";
const BAD_NAME: &str = "a device name is 1 to 32 characters out of a-z, 0-9 and `-`. Nothing \
was changed";
const NAME_TAKEN: &str = "a device with this name exists, or existed and was revoked; a name \
is not used twice. Nothing was changed";
const NO_SUCH_DEVICE: &str = "no device has this name (`rein hub device list` shows them). \
Nothing was changed";
const NO_RANDOMNESS: &str = "the system gave no random bytes for a token. Nothing was changed";

/// Every sentence a `rein hub device` command refuses with by its own
/// decision. Each is fixed text that names no device, id or stored value;
/// [`render_failure`] shows these, and only these, as they are.
pub const DEVICE_REFUSALS: [&str; 5] = [
    NOT_A_HUB,
    BAD_NAME,
    NAME_TAKEN,
    NO_SUCH_DEVICE,
    NO_RANDOMNESS,
];

/// A device that was just added. `token` exists here and nowhere else.
#[derive(Clone, PartialEq, Eq)]
pub struct AddedDevice {
    pub device_id: String,
    pub name: String,
    /// The bearer token of the device. Shown once by the caller.
    pub token: String,
}

impl std::fmt::Debug for AddedDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AddedDevice")
            .field("device_id", &self.device_id)
            .field("name", &self.name)
            .field("token", &"<not shown>")
            .finish()
    }
}

/// A row of `hub_devices` without the token's hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceInfo {
    pub device_id: String,
    pub name: String,
    pub created_at: String,
    pub revoked_at: Option<String>,
    pub last_push_at: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RevokeOutcome {
    /// The device was revoked before this call; nothing was written.
    pub already: bool,
}

/// Whether `name` may name a device: 1 to 32 of `a-z`, `0-9`, `-`.
pub fn valid_name(name: &str) -> bool {
    (1..=MAX_NAME_BYTES).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

/// The SHA-256 of a token, in hex: what `hub_devices.token_hash` holds.
fn token_hash(token: &str) -> String {
    format!("{:x}", Sha256::digest(token.as_bytes()))
}

/// Whether `token` has the form [`add`] gives one: the prefix and the
/// URL-safe base64 of [`TOKEN_RANDOM_BYTES`] bytes, unpadded.
pub fn well_formed(token: &str) -> bool {
    // 4 characters per 3 bytes, the last group short.
    const BODY: usize = (TOKEN_RANDOM_BYTES * 4).div_ceil(3);
    token.len() <= MAX_TOKEN_BYTES
        && token.strip_prefix(TOKEN_PREFIX).is_some_and(|body| {
            body.len() == BODY
                && body
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
        })
}

fn refuse(text: &str) -> ReinError {
    ReinError::Config(text.into())
}

fn audit(conn: &Connection, at: &str, device_id: &str, action: &str) -> ReinResult<()> {
    conn.execute(
        "INSERT INTO hub_audit (at, device_id, origin_id, action, rev)
         VALUES (?1, ?2, NULL, ?3, NULL)",
        rusqlite::params![at, device_id, action],
    )?;
    Ok(())
}

/// Adds a device named `name` and returns it with its token.
///
/// The token is [`TOKEN_PREFIX`] and the URL-safe base64 of
/// [`TOKEN_RANDOM_BYTES`] bytes from the system's generator (the one the
/// OAuth secrets come from). Only its SHA-256 is stored; the token is in
/// the returned value and nowhere else, and cannot be had again.
///
/// Refused, with nothing written, on a database that is not a hub
/// ([`super::is_hub`]), for a name that is not 1 to 32 of `a-z`, `0-9`,
/// `-`, and for a name a device has or had (a revoked device keeps its
/// name). The checks, the row and its audit row (`add`, no text) are one
/// transaction.
pub fn add(store: &SqliteStore, name: &str) -> ReinResult<AddedDevice> {
    let conn = store.conn();
    in_transaction(conn, || {
        if !super::is_hub(conn)? {
            return Err(refuse(NOT_A_HUB));
        }
        if !valid_name(name) {
            return Err(refuse(BAD_NAME));
        }
        let taken: bool = conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM hub_devices WHERE name = ?1)",
            rusqlite::params![name],
            |row| row.get(0),
        )?;
        if taken {
            return Err(refuse(NAME_TAKEN));
        }
        let random = crate::auth::oauth::store::random_token(TOKEN_RANDOM_BYTES)
            .map_err(|_| refuse(NO_RANDOMNESS))?;
        let token = format!("{TOKEN_PREFIX}{random}");
        let device_id = ulid::Ulid::new().to_string();
        let now = Utc::now().to_rfc3339();
        conn.execute(
            "INSERT INTO hub_devices (device_id, name, token_hash, created_at)
             VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![device_id, name, token_hash(&token), now],
        )?;
        audit(conn, &now, &device_id, AUDIT_ADD)?;
        Ok(AddedDevice {
            device_id,
            name: name.to_string(),
            token,
        })
    })
}

/// Every device, revoked ones included, by name. The token's hash is not
/// part of what is returned.
pub fn list(store: &SqliteStore) -> ReinResult<Vec<DeviceInfo>> {
    let mut stmt = store.conn().prepare(
        "SELECT device_id, name, created_at, revoked_at, last_push_at
           FROM hub_devices ORDER BY name",
    )?;
    let devices = stmt
        .query_map([], |row| {
            Ok(DeviceInfo {
                device_id: row.get(0)?,
                name: row.get(1)?,
                created_at: row.get(2)?,
                revoked_at: row.get(3)?,
                last_push_at: row.get(4)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(devices)
}

/// Revokes the device named `name`: writes `revoked_at` and an audit row
/// (`revoke`, no text) in one transaction. From then on its token
/// resolves to nothing, for every process, at the next request. What the
/// device uploaded stays. Revoking a revoked device changes nothing and
/// is no error; a name no device has is refused.
pub fn revoke(store: &SqliteStore, name: &str) -> ReinResult<RevokeOutcome> {
    let conn = store.conn();
    in_transaction(conn, || {
        let found: Option<(String, Option<String>)> = conn
            .query_row(
                "SELECT device_id, revoked_at FROM hub_devices WHERE name = ?1",
                rusqlite::params![name],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let Some((device_id, revoked_at)) = found else {
            return Err(refuse(NO_SUCH_DEVICE));
        };
        if revoked_at.is_some() {
            return Ok(RevokeOutcome { already: true });
        }
        let now = Utc::now().to_rfc3339();
        conn.execute(
            "UPDATE hub_devices SET revoked_at = ?2 WHERE device_id = ?1",
            rusqlite::params![device_id, now],
        )?;
        audit(conn, &now, &device_id, AUDIT_REVOKE)?;
        Ok(RevokeOutcome { already: false })
    })
}

/// The id of the device `token` belongs to: `None` for what is not a
/// token of this hub's form, for a token no device has, for the token of a
/// revoked device, and when the lookup fails (logged at debug).
///
/// Nothing is remembered between calls: every call reads `hub_devices`,
/// so a revoke by another process counts for the next request. The row is
/// found through the unique index on the hash, and the stored hash is then
/// compared with the computed one in constant time.
pub fn resolve(conn: &Connection, token: &str) -> Option<String> {
    match resolve_checked(conn, token) {
        Ok(device_id) => device_id,
        Err(error) => {
            tracing::debug!(error = %error, "device lookup failed");
            None
        }
    }
}

/// [`resolve`], with a failure of the lookup returned. What is not of a
/// token's form is `Ok(None)` before the database is asked.
pub(crate) fn resolve_checked(conn: &Connection, token: &str) -> ReinResult<Option<String>> {
    if !well_formed(token) {
        return Ok(None);
    }
    let computed = token_hash(token);
    let mut stmt = conn.prepare_cached(
        "SELECT device_id, token_hash, revoked_at IS NOT NULL
           FROM hub_devices WHERE token_hash = ?1",
    )?;
    let found = stmt
        .query_row(rusqlite::params![computed], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, bool>(2)?,
            ))
        })
        .optional()?;
    Ok(found.and_then(|(device_id, stored, revoked)| {
        let same: bool = stored.as_bytes().ct_eq(computed.as_bytes()).into();
        (same && !revoked).then_some(device_id)
    }))
}

/// Records that the device pushed now. An id no device has changes
/// nothing.
pub fn touch_last_push(conn: &Connection, device_id: &str) -> ReinResult<()> {
    conn.execute(
        "UPDATE hub_devices SET last_push_at = ?2 WHERE device_id = ?1",
        rusqlite::params![device_id, Utc::now().to_rfc3339()],
    )?;
    Ok(())
}

/// What `rein hub device add` prints: the one place the token is shown.
pub fn render_added(added: &AddedDevice) -> String {
    format!(
        "Device `{}` added.\n\
         Its token, which rein keeps only a hash of and cannot be shown again:\n\n  {}\n\n\
         On that device: `rein keys set REIN_HUB_TOKEN` with this token, then `rein hub enable \
         --hub <URL of this hub>`. If that device has uploaded to this hub before, under \
         another name, add `--reset`: without it a memory it uploaded before is sent again \
         only once it changes, whatever the pending count says.\n",
        added.name, added.token
    )
}

/// What `rein hub device list` prints: one line per device.
pub fn render_list(devices: &[DeviceInfo]) -> String {
    if devices.is_empty() {
        return "No devices.\n".to_string();
    }
    let mut out = String::new();
    for device in devices {
        // A name is checked when a device is added; the row is printed as
        // it is stored all the same, and a stored value is not trusted to
        // be printable.
        let printable = super::printable;
        let state = match &device.revoked_at {
            Some(at) => format!("revoked {}", printable(at)),
            None => "active".to_string(),
        };
        out.push_str(&format!(
            "{}  {}  added {}  last push {}\n",
            printable(&device.name),
            state,
            printable(&device.created_at),
            printable(device.last_push_at.as_deref().unwrap_or("never")),
        ));
    }
    out
}

/// What `rein hub device revoke` prints.
pub fn render_revoked(outcome: RevokeOutcome) -> String {
    if outcome.already {
        "The device was already revoked. Nothing was changed.\n".to_string()
    } else {
        "The device is revoked: its token is refused from the next request on.\n\
         What it uploaded stays, and stays behind its memories: no forget or edit reaches \
         those uploads any more, also not from the same machine once it is added again under \
         a new name.\n\
         Next: `rein hub device purge <name>` removes them. If the machine is added again \
         under a new name, purge only after it has uploaded everything again (on that machine: \
         `rein hub enable --hub <URL of this hub> --reset`, then `rein hub push` until \
         `rein hub status` shows nothing pending): until then the purge removes memories \
         only this device had uploaded. Leave the purge out only if \
         the hub is to keep what this device uploaded.\n"
            .to_string()
    }
}

/// What a `rein hub device` command reports for a failure: its own
/// refusals ([`DEVICE_REFUSALS`]) as they are, and for anything else what
/// [`crate::hub::admin::render_failure`] says, a fixed sentence with the
/// kind of the error and never its text. `command` is the subcommand's
/// name (`device add`, `device list`, `device revoke`).
pub fn render_failure(command: &'static str, error: &ReinError) -> String {
    if let ReinError::Config(text) = error {
        if DEVICE_REFUSALS.contains(&text.as_str()) {
            return error.to_string();
        }
    }
    crate::hub::admin::render_failure(command, error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::server::{is_hub, ROLE_SERVER};
    use crate::hub::state;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use base64::Engine as _;

    fn hub() -> SqliteStore {
        let store = SqliteStore::in_memory().unwrap();
        state::set(store.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
        store
    }

    fn open(dir: &tempfile::TempDir) -> SqliteStore {
        SqliteStore::new(&dir.path().join("hub.db"), "test-model", 8).unwrap()
    }

    fn refusal(result: ReinResult<impl std::fmt::Debug>) -> String {
        match result {
            Err(ReinError::Config(text)) => text,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn audit(store: &SqliteStore) -> Vec<String> {
        store
            .conn()
            .prepare(
                "SELECT device_id || '|' || action || '|' || quote(origin_id) || '|' || quote(rev)
                   FROM hub_audit ORDER BY seq",
            )
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(|row| row.unwrap())
            .collect()
    }

    /// The 32 bytes behind a token.
    fn raw_bytes(token: &str) -> Vec<u8> {
        URL_SAFE_NO_PAD
            .decode(token.strip_prefix(TOKEN_PREFIX).unwrap())
            .unwrap()
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// Every spelling of the token a leak could have: the token, its part
    /// after the prefix, and its bytes in hex and in the other base64s.
    fn spellings(token: &str) -> Vec<String> {
        let raw = raw_bytes(token);
        let body = token.strip_prefix(TOKEN_PREFIX).unwrap().to_string();
        vec![
            body,
            hex(&raw),
            hex(&raw).to_uppercase(),
            base64::engine::general_purpose::STANDARD.encode(&raw),
            base64::engine::general_purpose::STANDARD_NO_PAD.encode(&raw),
        ]
    }

    /// Every value of every column of every table, as text (a blob in
    /// hex), and every blob as bytes.
    fn dump(store: &SqliteStore) -> (Vec<String>, Vec<Vec<u8>>) {
        let conn = store.conn();
        let tables: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .map(|row| row.unwrap())
            .collect();
        assert!(tables.iter().any(|table| table == "hub_devices"));
        let mut texts = Vec::new();
        let mut blobs = Vec::new();
        let mut read = 0;
        for table in &tables {
            let Ok(mut stmt) = conn.prepare(&format!("SELECT * FROM \"{table}\"")) else {
                continue;
            };
            let columns = stmt.column_count();
            let Ok(mut rows) = stmt.query([]) else {
                continue;
            };
            read += 1;
            while let Ok(Some(row)) = rows.next() {
                for index in 0..columns {
                    match row.get_ref(index).unwrap() {
                        rusqlite::types::ValueRef::Text(text) => {
                            texts.push(String::from_utf8_lossy(text).into_owned())
                        }
                        rusqlite::types::ValueRef::Blob(blob) => {
                            texts.push(hex(blob));
                            blobs.push(blob.to_vec());
                        }
                        rusqlite::types::ValueRef::Integer(n) => texts.push(n.to_string()),
                        rusqlite::types::ValueRef::Real(n) => texts.push(n.to_string()),
                        rusqlite::types::ValueRef::Null => {}
                    }
                }
            }
        }
        assert!(
            read > 20,
            "only {read} of {} tables were read",
            tables.len()
        );
        (texts, blobs)
    }

    fn assert_absent(haystack: &str, token: &str, what: &str) {
        for spelling in spellings(token) {
            assert!(
                !haystack.contains(&spelling),
                "{what} holds the token as {spelling:?}"
            );
        }
    }

    /// Runs `body` and returns what it logged at every level.
    fn logged<T>(body: impl FnOnce() -> T) -> (T, String) {
        let captured = crate::hub::tests::Captured::default();
        let capture = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::TRACE)
                .with_ansi(false)
                .with_writer(captured.clone())
                .finish(),
        );
        // See `push::tests::info_and_warn_lines_carry_no_url_token_or_memory_text`
        // for why a second dispatcher exists while this one is used.
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
        let value = tracing::dispatcher::with_default(&capture, body);
        let log = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
        (value, log)
    }

    #[test]
    fn add_returns_a_token_of_the_documented_shape_and_stores_its_hash() {
        let store = hub();
        let added = add(&store, "laptop").unwrap();
        assert_eq!(added.name, "laptop");
        assert!(ulid::Ulid::from_string(&added.device_id).is_ok());
        assert!(added.token.starts_with("rhd_"));
        assert_eq!(raw_bytes(&added.token).len(), 32);
        assert!(well_formed(&added.token));

        let (name, hash, created_at, revoked_at, last_push_at): (
            String,
            String,
            String,
            Option<String>,
            Option<String>,
        ) = store
            .conn()
            .query_row(
                "SELECT name, token_hash, created_at, revoked_at, last_push_at
                   FROM hub_devices WHERE device_id = ?1",
                [&added.device_id],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                    ))
                },
            )
            .unwrap();
        assert_eq!(name, "laptop");
        assert_eq!(hash, hex(&Sha256::digest(added.token.as_bytes())));
        assert_eq!(hash.len(), 64);
        assert!(chrono::DateTime::parse_from_rfc3339(&created_at).is_ok());
        assert_eq!((revoked_at, last_push_at), (None, None));
        assert_eq!(
            audit(&store),
            [format!("{}|add|NULL|NULL", added.device_id)]
        );

        // Two devices never share an id or a token.
        let other = add(&store, "desktop").unwrap();
        assert_ne!(other.device_id, added.device_id);
        assert_ne!(other.token, added.token);
        assert_eq!(
            resolve(store.conn(), &added.token),
            Some(added.device_id.clone())
        );
        assert_eq!(resolve(store.conn(), &other.token), Some(other.device_id));
    }

    #[test]
    fn the_token_is_in_no_table_no_log_line_and_no_error() {
        let dir = tempfile::TempDir::new().unwrap();
        let store = open(&dir);
        state::set(store.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
        let ((added, errors), log) = logged(|| {
            let added = add(&store, "laptop").unwrap();
            let mut errors: Vec<ReinError> = Vec::new();
            assert_eq!(
                resolve(store.conn(), &added.token),
                Some(added.device_id.clone())
            );
            touch_last_push(store.conn(), &added.device_id).unwrap();
            errors.push(add(&store, "laptop").unwrap_err());
            errors.push(add(&store, "Lap Top").unwrap_err());
            errors.push(revoke(&store, "nobody").unwrap_err());
            list(&store).unwrap();
            assert!(!revoke(&store, "laptop").unwrap().already);
            assert_eq!(resolve(store.conn(), &added.token), None);
            errors.push(add(&store, "laptop").unwrap_err());
            // A lookup that fails inside the database.
            store
                .conn()
                .execute_batch("ALTER TABLE hub_devices RENAME TO hub_devices_away")
                .unwrap();
            assert_eq!(resolve(store.conn(), &added.token), None);
            errors.push(resolve_checked(store.conn(), &added.token).unwrap_err());
            errors.push(list(&store).unwrap_err());
            errors.push(revoke(&store, "laptop").unwrap_err());
            store
                .conn()
                .execute_batch("ALTER TABLE hub_devices_away RENAME TO hub_devices")
                .unwrap();
            (added, errors)
        });
        assert!(log.contains("device lookup failed"), "{log}");

        let (texts, blobs) = dump(&store);
        let raw = raw_bytes(&added.token);
        for text in &texts {
            assert_absent(text, &added.token, "a column");
        }
        for blob in &blobs {
            assert!(
                !blob.windows(raw.len()).any(|window| window == raw),
                "a blob holds the token's bytes"
            );
        }
        // The file itself, with its WAL.
        drop(store);
        for file in std::fs::read_dir(dir.path()).unwrap() {
            let path = file.unwrap().path();
            if !path.is_file() {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            assert!(
                !bytes.windows(raw.len()).any(|window| window == raw),
                "{name} holds the token's bytes"
            );
            assert_absent(&String::from_utf8_lossy(&bytes), &added.token, &name);
        }

        assert_absent(&log, &added.token, "the log");
        assert!(!log.contains("laptop"), "the log names the device: {log}");
        for error in &errors {
            for text in [
                error.to_string(),
                format!("{error:?}"),
                render_failure("device add", error),
            ] {
                assert_absent(&text, &added.token, "an error");
                assert!(
                    !text.contains("laptop"),
                    "an error names the device: {text}"
                );
            }
        }
        assert_absent(&format!("{added:?}"), &added.token, "Debug of the result");
        // What the commands print: only `add` shows the token.
        assert!(render_added(&added).contains(&added.token));
        let store = open(&dir);
        let devices = list(&store).unwrap();
        for text in [
            render_list(&devices),
            serde_json::to_string(&devices).unwrap(),
            format!("{devices:?}"),
            render_revoked(RevokeOutcome { already: false }),
        ] {
            assert_absent(&text, &added.token, "a command's output");
            assert!(!text.contains(&token_hash(&added.token)), "{text}");
        }
    }

    #[test]
    fn a_revoke_on_another_connection_counts_for_the_next_lookup() {
        let dir = tempfile::TempDir::new().unwrap();
        let first = open(&dir);
        state::set(first.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
        let second = open(&dir);
        let added = add(&second, "laptop").unwrap();
        let kept = add(&second, "desktop").unwrap();
        // The first connection resolves, also repeatedly.
        for _ in 0..3 {
            assert_eq!(
                resolve(first.conn(), &added.token),
                Some(added.device_id.clone())
            );
        }
        assert_eq!(
            revoke(&second, "laptop").unwrap(),
            RevokeOutcome { already: false }
        );
        assert_eq!(resolve(first.conn(), &added.token), None);
        assert_eq!(resolve(second.conn(), &added.token), None);
        assert_eq!(resolve(first.conn(), &kept.token), Some(kept.device_id));
    }

    #[test]
    fn revoke_is_idempotent_keeps_the_first_time_and_is_audited_once() {
        let store = hub();
        let added = add(&store, "laptop").unwrap();
        assert_eq!(
            revoke(&store, "laptop").unwrap(),
            RevokeOutcome { already: false }
        );
        let revoked_at = list(&store).unwrap()[0].revoked_at.clone();
        assert!(chrono::DateTime::parse_from_rfc3339(revoked_at.as_deref().unwrap()).is_ok());
        assert_eq!(
            revoke(&store, "laptop").unwrap(),
            RevokeOutcome { already: true }
        );
        assert_eq!(list(&store).unwrap()[0].revoked_at, revoked_at);
        assert_eq!(
            audit(&store),
            [
                format!("{}|add|NULL|NULL", added.device_id),
                format!("{}|revoke|NULL|NULL", added.device_id)
            ]
        );
        assert_eq!(refusal(revoke(&store, "nobody")), NO_SUCH_DEVICE);
        assert_eq!(refusal(revoke(&store, "No Body")), NO_SUCH_DEVICE);
        assert_eq!(audit(&store).len(), 2);
        // A revoked device keeps the database a hub.
        assert!(is_hub(store.conn()).unwrap());
    }

    #[test]
    fn a_name_is_used_once_also_after_its_device_was_revoked() {
        let store = hub();
        let added = add(&store, "laptop").unwrap();
        assert_eq!(refusal(add(&store, "laptop")), NAME_TAKEN);
        revoke(&store, "laptop").unwrap();
        assert_eq!(refusal(add(&store, "laptop")), NAME_TAKEN);
        let devices = list(&store).unwrap();
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].device_id, added.device_id);
        assert_eq!(audit(&store).len(), 2, "a refused add is not audited");
    }

    #[test]
    fn a_name_is_one_to_32_of_lowercase_letters_digits_and_hyphens() {
        let store = hub();
        let long = "a".repeat(33);
        for name in [
            "",
            long.as_str(),
            "Laptop",
            "lap top",
            "lap_top",
            "lap.top",
            "läptop",
            "laptop\n",
            " laptop",
            "lap/top",
            "笔记本",
        ] {
            assert!(!valid_name(name), "{name:?}");
            assert_eq!(refusal(add(&store, name)), BAD_NAME, "{name:?}");
        }
        assert!(list(&store).unwrap().is_empty());
        assert!(audit(&store).is_empty());
        let longest = "a".repeat(32);
        for name in ["a", "0", "-", "mac-mini-2", longest.as_str()] {
            assert!(valid_name(name), "{name:?}");
            add(&store, name).unwrap();
        }
        let names: Vec<String> = list(&store).unwrap().into_iter().map(|d| d.name).collect();
        assert_eq!(names, ["-", "0", "a", longest.as_str(), "mac-mini-2"]);
    }

    #[test]
    fn add_is_refused_on_a_database_that_is_not_a_hub() {
        let store = SqliteStore::in_memory().unwrap();
        assert_eq!(refusal(add(&store, "laptop")), NOT_A_HUB);
        // Before the name is looked at: the answer is about the database.
        assert_eq!(refusal(add(&store, "Lap Top")), NOT_A_HUB);
        assert!(list(&store).unwrap().is_empty());
        assert!(audit(&store).is_empty());
        assert!(!is_hub(store.conn()).unwrap());
        // A hub whose role was lost is still one while it holds a device.
        state::set(store.conn(), state::KEY_ROLE, ROLE_SERVER).unwrap();
        add(&store, "laptop").unwrap();
        state::remove(store.conn(), state::KEY_ROLE).unwrap();
        add(&store, "desktop").unwrap();
    }

    #[test]
    fn what_is_no_token_resolves_to_nothing_without_asking_the_database() {
        let store = hub();
        let added = add(&store, "laptop").unwrap();
        let body = added.token.strip_prefix(TOKEN_PREFIX).unwrap();
        let hash = token_hash(&added.token);
        let long = format!("rhd_{}", "A".repeat(600));
        let exactly_513 = format!("rhd_{}", "A".repeat(509));
        let not_tokens: Vec<String> = vec![
            String::new(),
            " ".into(),
            "rhd_".into(),
            body.to_string(),
            format!("RHD_{body}"),
            format!("rhd-{body}"),
            format!("Bearer {}", added.token),
            format!(" {}", added.token),
            format!("{} ", added.token),
            format!("{}\n", added.token),
            format!("{}=", added.token),
            format!("{}A", added.token),
            added.token[..added.token.len() - 1].to_string(),
            format!("rhd_{}", "+".repeat(43)),
            format!("rhd_{}", "é".repeat(43)),
            hash.clone(),
            format!("rhd_{hash}"),
            "' OR 1=1 --".into(),
            long,
            exactly_513,
            "\0".repeat(47),
        ];
        // With the table away a lookup that reaches the database fails.
        store
            .conn()
            .execute_batch("ALTER TABLE hub_devices RENAME TO hub_devices_away")
            .unwrap();
        assert!(resolve_checked(store.conn(), &added.token).is_err());
        for candidate in &not_tokens {
            assert!(!well_formed(candidate), "{candidate:?}");
            assert!(
                matches!(resolve_checked(store.conn(), candidate), Ok(None)),
                "{candidate:?}"
            );
            assert_eq!(resolve(store.conn(), candidate), None);
        }
        store
            .conn()
            .execute_batch("ALTER TABLE hub_devices_away RENAME TO hub_devices")
            .unwrap();
        for candidate in &not_tokens {
            assert_eq!(resolve(store.conn(), candidate), None, "{candidate:?}");
        }
        // A token of the right shape that no device has.
        let unknown = format!("rhd_{}", URL_SAFE_NO_PAD.encode([7u8; 32]));
        assert!(well_formed(&unknown));
        assert!(matches!(resolve_checked(store.conn(), &unknown), Ok(None)));
        assert_eq!(
            resolve(store.conn(), &added.token),
            Some(added.device_id.clone())
        );
    }

    /// The row is found by the hash and then compared in full: a row whose
    /// stored hash is not the hash of the presented token does not match.
    #[test]
    fn a_stored_hash_that_is_not_the_tokens_hash_matches_nothing() {
        let store = hub();
        let added = add(&store, "laptop").unwrap();
        for stored in [
            token_hash(&added.token).to_uppercase(),
            token_hash(&added.token)[..63].to_string(),
            added.token.clone(),
            String::new(),
        ] {
            store
                .conn()
                .execute("UPDATE hub_devices SET token_hash = ?1", [&stored])
                .unwrap();
            assert_eq!(resolve(store.conn(), &added.token), None, "{stored:?}");
        }
        // A hash stored as a blob is not a hash this code wrote.
        store
            .conn()
            .execute(
                "UPDATE hub_devices SET token_hash = CAST(?1 AS BLOB)",
                [token_hash(&added.token)],
            )
            .unwrap();
        assert_eq!(resolve(store.conn(), &added.token), None);
    }

    #[test]
    fn touch_last_push_writes_the_time_of_the_push_for_that_device_only() {
        let store = hub();
        let a = add(&store, "laptop").unwrap();
        add(&store, "desktop").unwrap();
        touch_last_push(store.conn(), &a.device_id).unwrap();
        let devices = list(&store).unwrap();
        assert_eq!(devices[0].name, "desktop");
        assert_eq!(devices[0].last_push_at, None);
        let at = devices[1].last_push_at.as_deref().unwrap();
        assert!(chrono::DateTime::parse_from_rfc3339(at).is_ok());
        // An id no device has changes nothing and is no error.
        touch_last_push(store.conn(), "nobody").unwrap();
        assert_eq!(audit(&store).len(), 2, "a push is not audited");
    }

    #[test]
    fn what_the_commands_print() {
        let added = AddedDevice {
            device_id: "01J0000000000000000000000A".into(),
            name: "laptop".into(),
            token: format!("rhd_{}", URL_SAFE_NO_PAD.encode([9u8; 32])),
        };
        let text = render_added(&added);
        assert_eq!(text.matches(&added.token).count(), 1);
        assert!(text.contains("laptop"));
        assert!(text.contains("cannot be shown again"), "{text}");
        assert!(text.contains("rein keys set REIN_HUB_TOKEN"), "{text}");
        assert!(
            text.contains("--reset"),
            "a device that uploaded before needs it: {text}"
        );

        assert_eq!(render_list(&[]), "No devices.\n");
        // A stored name is printed with its control characters escaped.
        let odd = DeviceInfo {
            device_id: "01J0000000000000000000000B".into(),
            name: "desk\u{1b}[2J\nlaptop  active".into(),
            created_at: "t".into(),
            last_push_at: None,
            revoked_at: None,
        };
        let listed = render_list(&[odd]);
        assert_eq!(listed.lines().count(), 1, "{listed:?}");
        assert!(
            listed.starts_with("desk\\u{1b}[2J\\u{a}laptop  active  active"),
            "{listed:?}"
        );
        // So is every other stored value of a row: a time is text too.
        let hostile = "x\u{1b}[2J\ny\u{202e}";
        for field in 0..3 {
            let mut row = DeviceInfo {
                device_id: "01J0000000000000000000000C".into(),
                name: "desk".into(),
                created_at: "t".into(),
                last_push_at: Some("t".into()),
                revoked_at: Some("t".into()),
            };
            match field {
                0 => row.created_at = hostile.into(),
                1 => row.last_push_at = Some(hostile.into()),
                _ => row.revoked_at = Some(hostile.into()),
            }
            let listed = render_list(&[row]);
            assert_eq!(listed.lines().count(), 1, "field {field}: {listed:?}");
            assert!(
                listed.contains("x\\u{1b}[2J\\u{a}y\\u{202e}"),
                "field {field}: {listed:?}"
            );
            assert!(
                !listed.contains('\u{1b}') && !listed.contains('\u{202e}'),
                "field {field}: {listed:?}"
            );
        }
        let devices = [
            DeviceInfo {
                device_id: "01J0000000000000000000000A".into(),
                name: "desktop".into(),
                created_at: "2026-03-02T10:00:00+00:00".into(),
                revoked_at: Some("2026-03-04T10:00:00+00:00".into()),
                last_push_at: Some("2026-03-03T10:00:00+00:00".into()),
            },
            DeviceInfo {
                device_id: "01J0000000000000000000000B".into(),
                name: "laptop".into(),
                created_at: "2026-03-02T11:00:00+00:00".into(),
                revoked_at: None,
                last_push_at: None,
            },
        ];
        let text = render_list(&devices);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "{text}");
        assert!(lines[0].starts_with("desktop") && lines[0].contains("revoked"));
        assert!(lines[0].contains("2026-03-03T10:00:00+00:00"));
        assert!(lines[1].starts_with("laptop") && lines[1].contains("active"));
        assert!(lines[1].contains("never"), "{text}");
        let json = serde_json::to_value(&devices[..]).unwrap();
        assert_eq!(json[1]["name"], "laptop");
        assert!(json[1]["revoked_at"].is_null());
        assert!(json[0].get("token_hash").is_none());

        assert!(render_revoked(RevokeOutcome { already: false }).contains("revoked"));
        let revoked = render_revoked(RevokeOutcome { already: false });
        assert!(
            revoked.contains("Next: `rein hub device purge"),
            "the purge is named as the next step: {revoked}"
        );
        assert!(
            revoked.contains("purge only after it has uploaded everything again"),
            "and when not to run it yet: {revoked}"
        );
        assert!(revoked.contains("forget"), "{revoked}");
        assert!(render_revoked(RevokeOutcome { already: true }).contains("already"));
    }

    #[test]
    fn a_refusal_is_shown_as_it_is_and_any_other_failure_by_kind_only() {
        for refusal in DEVICE_REFUSALS {
            let error = ReinError::Config(refusal.to_string());
            assert_eq!(
                render_failure("device add", &error),
                format!("config error: {refusal}")
            );
        }
        let error = ReinError::Config("the file /home/someone/hub.db is gone".into());
        let text = render_failure("device list", &error);
        assert!(!text.contains("someone"), "{text}");
        assert!(text.contains("device list"), "{text}");
    }
}
