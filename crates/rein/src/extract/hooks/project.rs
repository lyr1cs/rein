//! Which project a memory belongs to, derived from the git checkout a hook
//! or command ran in. Stored as a `project:<id>` keyword next to the
//! existing `agent:<label>` keyword.

use std::io::Read;
use std::path::{Component, Path, PathBuf};

pub const AGENT_KEYWORD_PREFIX: &str = "agent:";
pub const PROJECT_KEYWORD_PREFIX: &str = "project:";

const MAX_PROJECT_CHARS: usize = 120;
const MAX_ANCESTOR_DEPTH: usize = 40;
/// Size caps for the git files read during detection. A larger file is
/// treated as unreadable.
const MAX_POINTER_BYTES: u64 = 64 * 1024;
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

/// True for the keywords that say who wrote a memory and where.
pub fn is_provenance_keyword(keyword: &str) -> bool {
    keyword.starts_with(AGENT_KEYWORD_PREFIX) || keyword.starts_with(PROJECT_KEYWORD_PREFIX)
}

pub fn project_keyword(project: &str) -> String {
    format!("{PROJECT_KEYWORD_PREFIX}{project}")
}

/// Append the project keyword unless it is blank or already present.
pub fn push_project_keyword(keywords: &mut Vec<String>, project: Option<&str>) {
    let Some(project) = project.map(str::trim) else {
        return;
    };
    if project.is_empty() {
        return;
    }
    let keyword = project_keyword(project);
    if !keywords.iter().any(|k| k == &keyword) {
        keywords.push(keyword);
    }
}

fn sanitize(raw: &str) -> Option<String> {
    let lowered = raw.trim().trim_matches('/').to_lowercase();
    let cleaned: String = lowered
        .chars()
        .map(|c| {
            if c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '/' | '-') {
                c
            } else {
                '-'
            }
        })
        .take(MAX_PROJECT_CHARS)
        .collect();
    let cleaned = cleaned.trim_matches(['/', '-']).to_string();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned)
    }
}

/// Remove one pair of surrounding double quotes, if present.
fn strip_quotes(text: &str) -> &str {
    let text = text.trim();
    text.strip_prefix('"')
        .and_then(|inner| inner.strip_suffix('"'))
        .map_or(text, str::trim)
}

fn is_scheme(text: &str) -> bool {
    let mut chars = text.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '.' | '-'))
}

fn is_host(text: &str) -> bool {
    !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-'))
}

fn is_scp_user(text: &str) -> bool {
    !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// `scheme://[userinfo@]host[:port]/path`, already split at `://`.
fn split_scheme_remote<'a>(scheme: &str, rest: &'a str) -> Option<(&'a str, &'a str)> {
    if !is_scheme(scheme) || scheme.eq_ignore_ascii_case("file") {
        return None;
    }
    // Everything up to the last `@` is user info and is dropped before the
    // host and path are told apart, so no part of a password can end up in
    // either. A prefix holding `/` only counts as user info when it has the
    // `user:password` shape; otherwise the `@` sits in the path. Digits
    // alone between the `:` and the `/` are a `host:port/`, not a password.
    let rest = match rest.rsplit_once('@') {
        Some((userinfo, rest)) => {
            if userinfo.contains('%') {
                return None;
            }
            if let Some((before_slash, _)) = userinfo.split_once('/') {
                let (_, after_colon) = before_slash.split_once(':')?;
                if after_colon.chars().all(|c| c.is_ascii_digit()) {
                    return None;
                }
            }
            rest
        }
        None => rest,
    };
    let (authority, path) = rest.split_once('/')?;
    let host = match authority.split_once(':') {
        Some((host, port)) => {
            if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
                return None;
            }
            host
        }
        None => authority,
    };
    if !is_host(host) || path.starts_with(['/', '~']) {
        return None;
    }
    Some((host, path))
}

/// scp-style `[user@]host:path`.
fn split_scp_remote(url: &str) -> Option<(&str, &str)> {
    let (rest, had_user) = match url.rsplit_once('@') {
        Some((user, rest)) => {
            if !is_scp_user(user) {
                return None;
            }
            (rest, true)
        }
        None => (url, false),
    };
    let (host, path) = rest.split_once(':')?;
    // Without a user part, a host with no dot is more likely a local path
    // or a drive letter than a server.
    if !is_host(host) || (!had_user && !host.contains('.')) || path.starts_with(['/', '~']) {
        return None;
    }
    Some((host, path))
}

/// Reduce a git remote URL to `host/owner/repo`. Only the two standard
/// shapes are accepted, `scheme://[userinfo@]host[:port]/path` and scp-style
/// `[user@]host:path`; anything else returns `None` rather than being
/// salvaged. Query strings, fragments, credentials and ports are dropped,
/// and local or home-relative paths and paths with a `.` or `..` segment
/// are refused, so neither a secret nor a filesystem path is stored.
pub fn normalize_remote_url(url: &str) -> Option<String> {
    let url = strip_quotes(url);
    let url = match url.find(['?', '#']) {
        Some(cut) => {
            if url[cut..].contains('@') {
                return None;
            }
            url[..cut].trim()
        }
        None => url,
    };
    let (host, path) = match url.split_once("://") {
        Some((scheme, rest)) => split_scheme_remote(scheme, rest)?,
        None => split_scp_remote(url)?,
    };
    let path = path.trim_end_matches('/');
    let path = path.strip_suffix(".git").unwrap_or(path);
    if path.is_empty() || path.split('/').any(|segment| matches!(segment, "." | "..")) {
        return None;
    }
    sanitize(&format!("{host}/{path}"))
}

/// Read a regular file of at most `cap` bytes as UTF-8. Anything else,
/// including a larger file, reads as `None`.
fn read_capped(path: &Path, cap: u64) -> Option<String> {
    if !std::fs::metadata(path).ok()?.is_file() {
        return None;
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .ok()?
        .take(cap + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > cap {
        return None;
    }
    String::from_utf8(bytes).ok()
}

fn same_dir(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// The checkout containing `start`: the directory holding the `.git` entry,
/// and the shared git directory that entry leads to. The walk does not go
/// above `ceiling`.
fn find_repo(start: &Path, ceiling: Option<&Path>) -> Option<(PathBuf, PathBuf)> {
    for dir in start.ancestors().take(MAX_ANCESTOR_DEPTH) {
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            return Some((dir.to_path_buf(), dot_git));
        }
        if dot_git.is_file() {
            let text = read_capped(&dot_git, MAX_POINTER_BYTES)?;
            let target = text.lines().next()?.strip_prefix("gitdir:")?.trim();
            let git_dir = if Path::new(target).is_absolute() {
                PathBuf::from(target)
            } else {
                dir.join(target)
            };
            let shared = match read_capped(&git_dir.join("commondir"), MAX_POINTER_BYTES) {
                Some(common) => git_dir.join(common.trim()),
                None => git_dir,
            };
            return Some((dir.to_path_buf(), shared));
        }
        if ceiling.is_some_and(|ceiling| same_dir(dir, ceiling)) {
            break;
        }
    }
    None
}

/// True for a `[remote "origin"]` section header. The keyword is matched
/// without regard to ASCII case; the name is matched exactly.
fn is_origin_header(line: &str) -> bool {
    let Some(inner) = line
        .strip_prefix('[')
        .and_then(|rest| rest.split_once(']'))
        .map(|(inner, _)| inner.trim())
    else {
        return false;
    };
    let split = inner
        .find(|c: char| c == '"' || c.is_ascii_whitespace())
        .unwrap_or(inner.len());
    let (keyword, name) = inner.split_at(split);
    keyword.eq_ignore_ascii_case("remote") && name.trim_start_matches([' ', '\t']) == "\"origin\""
}

/// A config value without its trailing comment and surrounding quotes. A
/// comment starts at an unquoted `;` or `#` that follows whitespace.
fn config_value(raw: &str) -> &str {
    let mut in_quotes = false;
    let mut after_space = false;
    let mut end = raw.len();
    for (index, c) in raw.char_indices() {
        if c == '"' {
            in_quotes = !in_quotes;
        } else if !in_quotes && after_space && matches!(c, ';' | '#') {
            end = index;
            break;
        }
        after_space = c.is_whitespace();
    }
    strip_quotes(&raw[..end])
}

fn origin_url(config_text: &str) -> Option<String> {
    let mut in_origin = false;
    for line in config_text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_origin = is_origin_header(line);
            continue;
        }
        if !in_origin {
            continue;
        }
        if let Some((key, value)) = line.split_once('=') {
            if key.trim().eq_ignore_ascii_case("url") {
                return Some(config_value(value).to_string());
            }
        }
    }
    None
}

/// Detection with every outside input passed in: the home directory, and a
/// `ceiling` above which the upward walk does not look.
///
/// `start` must be absolute, so the answer never depends on this process's
/// working directory. It is resolved before the walk, so `..` components and
/// symlinks cannot make a neighbouring checkout look like an ancestor. A
/// checkout rooted at the home directory is not a project: it would claim
/// every directory below it, and its name is the account name.
fn detect_in(start: &Path, home: Option<&Path>, ceiling: Option<&Path>) -> Option<String> {
    if !start.is_absolute() {
        return None;
    }
    let start = match start.canonicalize() {
        Ok(resolved) => resolved,
        Err(_) => {
            if start.components().any(|c| c == Component::ParentDir) {
                return None;
            }
            start.to_path_buf()
        }
    };
    let (root, git_dir) = find_repo(&start, ceiling)?;
    if home.is_some_and(|home| same_dir(&root, home)) {
        return None;
    }
    if let Some(project) = read_capped(&git_dir.join("config"), MAX_CONFIG_BYTES)
        .and_then(|text| origin_url(&text))
        .and_then(|url| normalize_remote_url(&url))
    {
        return Some(project);
    }
    sanitize(root.file_name()?.to_str()?)
}

/// `detect_project` with the home directory passed in.
fn detect_project_with_home(start: &Path, home: Option<&Path>) -> Option<String> {
    detect_in(start, home, None)
}

/// Identify the project for an absolute directory inside a git checkout.
pub fn detect_project(start: &Path) -> Option<String> {
    let home = crate::init::user_home();
    detect_project_with_home(start, home.as_deref())
}

/// The project for a hook payload, from its `cwd` field. Only an absolute
/// `cwd` is used.
pub fn hook_project(input: &str) -> Option<String> {
    let json: serde_json::Value = serde_json::from_str(input).ok()?;
    let cwd = Path::new(json.get("cwd")?.as_str()?);
    if !cwd.is_absolute() {
        return None;
    }
    detect_project(cwd)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Detection confined to `ceiling`, with no home directory, so a test
    /// never depends on what lies above its tempdir or on the real `HOME`.
    fn detect_under(ceiling: &Path, start: &Path) -> Option<String> {
        detect_in(start, None, Some(ceiling))
    }

    #[test]
    fn normalizes_scp_style_remote() {
        assert_eq!(
            normalize_remote_url("git@github.com:Owner/Repo.git").as_deref(),
            Some("github.com/owner/repo")
        );
    }

    #[test]
    fn normalizes_https_remote_and_drops_credentials() {
        assert_eq!(
            normalize_remote_url("https://user:s3cret@github.com/Owner/Repo.git").as_deref(),
            Some("github.com/owner/repo")
        );
        assert_eq!(
            normalize_remote_url("https://github.com/owner/repo/").as_deref(),
            Some("github.com/owner/repo")
        );
    }

    #[test]
    fn normalizes_ssh_url_with_port() {
        assert_eq!(
            normalize_remote_url("ssh://git@example.org:2222/team/tool.git").as_deref(),
            Some("example.org/team/tool")
        );
    }

    #[test]
    fn local_remotes_are_not_used() {
        assert_eq!(normalize_remote_url("/srv/git/repo.git"), None);
        assert_eq!(normalize_remote_url("file:///srv/git/repo.git"), None);
        assert_eq!(normalize_remote_url("../sibling"), None);
        assert_eq!(normalize_remote_url("   "), None);
    }

    #[test]
    fn detects_project_from_origin_remote() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("checkout");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::write(
            repo.join(".git/config"),
            "[core]\n\tbare = false\n[remote \"upstream\"]\n\turl = https://example.org/other/thing.git\n[remote \"origin\"]\n\turl = git@github.com:acme/widgets.git\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n",
        )
        .unwrap();
        let nested = repo.join("src/deep");
        std::fs::create_dir_all(&nested).unwrap();
        assert_eq!(
            detect_under(dir.path(), &nested).as_deref(),
            Some("github.com/acme/widgets")
        );
    }

    #[test]
    fn falls_back_to_repo_directory_name_without_a_remote() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("My Notes");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::write(repo.join(".git/config"), "[core]\n\tbare = false\n").unwrap();
        assert_eq!(detect_under(dir.path(), &repo).as_deref(), Some("my-notes"));
    }

    #[test]
    fn follows_a_worktree_git_file_to_the_shared_config() {
        let dir = tempfile::tempdir().unwrap();
        let main = dir.path().join("main");
        let gitdir = main.join(".git/worktrees/feature");
        std::fs::create_dir_all(&gitdir).unwrap();
        std::fs::write(
            main.join(".git/config"),
            "[remote \"origin\"]\n\turl = https://github.com/acme/widgets\n",
        )
        .unwrap();
        std::fs::write(gitdir.join("commondir"), "../..\n").unwrap();
        let wt = dir.path().join("wt");
        std::fs::create_dir_all(&wt).unwrap();
        std::fs::write(wt.join(".git"), format!("gitdir: {}\n", gitdir.display())).unwrap();
        assert_eq!(
            detect_under(dir.path(), &wt).as_deref(),
            Some("github.com/acme/widgets")
        );
    }

    #[test]
    fn no_repository_means_no_project() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(detect_under(dir.path(), dir.path()), None);
    }

    #[test]
    fn hook_project_reads_cwd_from_the_payload() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::write(
            repo.join(".git/config"),
            "[remote \"origin\"]\n\turl = git@github.com:acme/widgets.git\n",
        )
        .unwrap();
        let payload = serde_json::json!({ "cwd": repo.to_string_lossy() }).to_string();
        assert_eq!(
            hook_project(&payload).as_deref(),
            Some("github.com/acme/widgets")
        );
        assert_eq!(hook_project("{}"), None);
        assert_eq!(hook_project("not json"), None);
    }

    #[test]
    fn push_project_keyword_adds_once() {
        let mut keywords = vec!["agent:codex".to_string()];
        push_project_keyword(&mut keywords, Some("github.com/acme/widgets"));
        push_project_keyword(&mut keywords, Some("github.com/acme/widgets"));
        push_project_keyword(&mut keywords, None);
        assert_eq!(
            keywords,
            vec![
                "agent:codex".to_string(),
                "project:github.com/acme/widgets".to_string()
            ]
        );
    }

    #[test]
    fn is_provenance_keyword_matches_agent_and_project_only() {
        assert!(is_provenance_keyword("agent:claude-code"));
        assert!(is_provenance_keyword("project:github.com/acme/widgets"));
        assert!(!is_provenance_keyword("source:subagent"));
        assert!(!is_provenance_keyword("rust"));
    }

    #[test]
    fn credentials_with_a_slash_never_survive() {
        assert_eq!(
            normalize_remote_url("https://user:pa/ss@github.com/acme/widgets.git").as_deref(),
            Some("github.com/acme/widgets")
        );
    }

    #[test]
    fn an_at_sign_in_the_path_after_a_port_is_refused() {
        assert_eq!(
            normalize_remote_url("https://host:8443/acme/@scope/repo"),
            None
        );
        assert_eq!(normalize_remote_url("https://host:/acme/@scope/repo"), None);
    }

    #[test]
    fn dot_segments_in_the_path_are_refused() {
        for url in [
            "git@host:../x",
            "https://github.com/acme/../widgets",
            "https://github.com/acme/./widgets",
            "git@host:acme/..git",
            "git@host:acme/...git",
        ] {
            assert_eq!(normalize_remote_url(url), None, "case {url}");
        }
        assert_eq!(
            normalize_remote_url("https://github.com/acme/widgets.git").as_deref(),
            Some("github.com/acme/widgets")
        );
    }

    #[test]
    fn an_at_sign_only_in_the_path_does_not_keep_the_prefix() {
        assert_eq!(
            normalize_remote_url("https://github.com/acme/widgets@v2"),
            None
        );
        assert_eq!(
            normalize_remote_url("https://gitlab.com/group/@scope/repo"),
            None
        );
    }

    #[test]
    fn scp_style_remote_with_a_bare_host_still_normalizes() {
        assert_eq!(
            normalize_remote_url("git@buildbox:team/tool.git").as_deref(),
            Some("buildbox/team/tool")
        );
        assert_eq!(normalize_remote_url("/srv/a@b:c/repo"), None);
    }

    #[test]
    fn query_strings_and_fragments_are_dropped() {
        let got = normalize_remote_url("https://github.com/acme/widgets.git?token=abc#frag");
        assert_eq!(got.as_deref(), Some("github.com/acme/widgets"));
        let got = got.unwrap();
        assert!(!got.contains("token"));
        assert!(!got.contains("abc"));
        assert_eq!(
            normalize_remote_url("https://github.com/acme/widgets#frag?x=1").as_deref(),
            Some("github.com/acme/widgets")
        );
    }

    #[test]
    fn an_at_sign_after_a_query_or_fragment_mark_is_refused() {
        for url in [
            "https://user:pa/ss?x@github.com/acme/widgets.git",
            "https://user:pa/ss#x@github.com/acme/widgets.git",
            "first.last:pa#ss@host:repo",
        ] {
            assert_eq!(normalize_remote_url(url), None, "case {url}");
        }
    }

    #[test]
    fn server_side_paths_are_refused() {
        for url in [
            "alice@nas.local:/home/alice/git/x.git",
            "alice@nas.local:~/git/x.git",
            "ssh://nas.local/~alice/x.git",
            "ssh://nas.local//home/alice/git/x.git",
        ] {
            assert_eq!(normalize_remote_url(url), None, "case {url}");
        }
    }

    #[test]
    fn surrounding_quotes_are_stripped_before_parsing() {
        assert_eq!(
            normalize_remote_url("\"file://nas/volume1/alice/repo.git\""),
            None
        );
        assert_eq!(
            normalize_remote_url("\"https://github.com/acme/widgets.git\"").as_deref(),
            Some("github.com/acme/widgets")
        );
        assert_eq!(
            normalize_remote_url("\"https://user:tok@github.com/a/b.git\"").as_deref(),
            Some("github.com/a/b")
        );
    }

    #[test]
    fn malformed_remotes_are_refused() {
        for url in [
            "https://user%3Atoken%40github.com/acme/w",
            "https://us%65r:tok@github.com/acme/w",
            "/Users/alice/a://b/c/d",
            "ssh://git@[::1]:22/a/b",
            "https://github.com:80a/acme/w",
            "https://github.com:/acme/w",
            "C:\\Users\\alice\\repo",
            "al/ice@nas.local:git/x.git",
            "al:ice@nas.local:git/x.git",
        ] {
            assert_eq!(normalize_remote_url(url), None, "case {url}");
        }
    }

    #[test]
    fn userinfo_ends_at_the_last_at_sign() {
        assert_eq!(
            normalize_remote_url("https://user:p@ss@github.com/acme/widgets.git").as_deref(),
            Some("github.com/acme/widgets")
        );
    }

    #[test]
    fn a_numeric_port_is_dropped() {
        assert_eq!(
            normalize_remote_url("https://github.com:8443/acme/widgets.git").as_deref(),
            Some("github.com/acme/widgets")
        );
    }

    #[test]
    fn origin_section_header_is_matched_exactly() {
        let url = Some("https://github.com/acme/widgets.git".to_string());
        for header in [
            "[remote \"origin\"]",
            "[REMOTE \"origin\"]",
            "[Remote \t  \"origin\"]",
        ] {
            let config = format!("{header}\n\turl = https://github.com/acme/widgets.git\n");
            assert_eq!(origin_url(&config), url, "case {header}");
        }
        for header in [
            "[remote \"ori gin\"]",
            "[remote \"Origin\"]",
            "[remotes \"origin\"]",
            "[remote \"origin2\"]",
        ] {
            let config = format!("{header}\n\turl = https://github.com/acme/widgets.git\n");
            assert_eq!(origin_url(&config), None, "case {header}");
        }
    }

    #[test]
    fn origin_url_key_is_case_insensitive() {
        assert_eq!(
            origin_url("[remote \"origin\"]\n\tURL = https://github.com/acme/widgets.git\n"),
            Some("https://github.com/acme/widgets.git".to_string())
        );
    }

    #[test]
    fn origin_url_value_loses_comments_and_quotes() {
        let got = origin_url(
            "[remote \"origin\"]\n\turl = https://github.com/acme/widgets.git ; mirror\n",
        );
        assert_eq!(
            got.as_deref().and_then(normalize_remote_url).as_deref(),
            Some("github.com/acme/widgets")
        );
        assert_eq!(
            origin_url(
                "[remote \"origin\"]\n\turl = \"https://github.com/acme/widgets.git\" # x\n"
            ),
            Some("https://github.com/acme/widgets.git".to_string())
        );
        assert_eq!(
            origin_url("[remote \"origin\"]\n\turl = \"https://example.org/a ;b/c\"\n"),
            Some("https://example.org/a ;b/c".to_string())
        );
    }

    fn home_repo_with_remote() -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        std::fs::create_dir_all(home.join(".git")).unwrap();
        std::fs::write(
            home.join(".git/config"),
            "[remote \"origin\"]\n\turl = git@github.com:acme/dotfiles.git\n",
        )
        .unwrap();
        let sub = home.join("some/sub");
        std::fs::create_dir_all(&sub).unwrap();
        (dir, home, sub)
    }

    #[test]
    fn a_repository_rooted_at_home_is_not_a_project() {
        let (dir, home, sub) = home_repo_with_remote();
        assert_eq!(detect_in(&sub, Some(&home), Some(dir.path())), None);
        assert_eq!(detect_in(&home, Some(&home), Some(dir.path())), None);
    }

    #[test]
    fn a_repository_elsewhere_than_home_is_still_a_project() {
        let (dir, _home, sub) = home_repo_with_remote();
        assert_eq!(
            detect_in(&sub, None, Some(dir.path())).as_deref(),
            Some("github.com/acme/dotfiles")
        );
        let other = dir.path().join("other-home");
        std::fs::create_dir_all(&other).unwrap();
        assert_eq!(
            detect_in(&sub, Some(&other), Some(dir.path())).as_deref(),
            Some("github.com/acme/dotfiles")
        );
    }

    #[test]
    fn worktree_without_a_remote_falls_back_to_its_own_directory_name() {
        let dir = tempfile::tempdir().unwrap();
        let main = dir.path().join("main");
        let gitdir = main.join(".git/worktrees/feature");
        std::fs::create_dir_all(&gitdir).unwrap();
        std::fs::write(main.join(".git/config"), "[core]\n\tbare = false\n").unwrap();
        std::fs::write(gitdir.join("commondir"), "../..\n").unwrap();
        let wt = dir.path().join("Feature Tree");
        std::fs::create_dir_all(wt.join("src")).unwrap();
        std::fs::write(wt.join(".git"), format!("gitdir: {}\n", gitdir.display())).unwrap();
        assert_eq!(
            detect_under(dir.path(), &wt.join("src")).as_deref(),
            Some("feature-tree")
        );
    }

    fn repo_with_remote(root: &Path, name: &str) -> PathBuf {
        let repo = root.join(name);
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::write(
            repo.join(".git/config"),
            "[remote \"origin\"]\n\turl = git@github.com:acme/widgets.git\n",
        )
        .unwrap();
        repo
    }

    #[test]
    fn the_walk_stops_at_the_ceiling() {
        let dir = tempfile::tempdir().unwrap();
        let repo = repo_with_remote(dir.path(), "outer");
        let inner = repo.join("a/b");
        std::fs::create_dir_all(&inner).unwrap();
        assert_eq!(detect_in(&inner, None, Some(&repo.join("a"))), None);
        assert_eq!(
            detect_in(&inner, None, Some(&repo)).as_deref(),
            Some("github.com/acme/widgets")
        );
    }

    #[test]
    fn parent_components_are_resolved_before_walking() {
        let dir = tempfile::tempdir().unwrap();
        let repo = repo_with_remote(dir.path(), "proj");
        std::fs::create_dir_all(dir.path().join("other")).unwrap();
        let start = repo.join("..").join("other");
        assert_eq!(detect_under(dir.path(), &start), None);
        // A start that cannot be resolved is not walked lexically either.
        assert_eq!(
            detect_under(dir.path(), &repo.join("gone").join("..")),
            None
        );
    }

    #[test]
    fn a_relative_start_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let repo = repo_with_remote(dir.path(), "repo").canonicalize().unwrap();
        // Spell the repository relative to the current directory: up to the
        // filesystem root, then down again. Whether it resolves is not
        // asserted, because another test in this crate changes the process
        // working directory while it runs.
        let cwd = std::env::current_dir().unwrap().canonicalize().unwrap();
        let mut relative = PathBuf::new();
        for component in cwd.components() {
            if matches!(component, std::path::Component::Normal(_)) {
                relative.push("..");
            }
        }
        for component in repo.components() {
            if let std::path::Component::Normal(part) = component {
                relative.push(part);
            }
        }
        assert!(relative.is_relative());
        assert_eq!(detect_in(&relative, None, None), None);
        assert_eq!(detect_project_with_home(&relative, None), None);
        let payload = serde_json::json!({ "cwd": relative.to_string_lossy() }).to_string();
        assert_eq!(hook_project(&payload), None);
        assert_eq!(hook_project(r#"{"cwd": ""}"#), None);
        assert_eq!(hook_project(r#"{"cwd": "relative/dir"}"#), None);
        assert_eq!(hook_project(r#"{"cwd": "."}"#), None);
    }

    #[test]
    fn an_oversized_git_file_is_treated_as_unreadable() {
        let dir = tempfile::tempdir().unwrap();
        let main = repo_with_remote(dir.path(), "main");
        let gitdir = main.join(".git/worktrees/feature");
        std::fs::create_dir_all(&gitdir).unwrap();
        std::fs::write(gitdir.join("commondir"), "../..\n").unwrap();
        let wt = dir.path().join("wt");
        std::fs::create_dir_all(&wt).unwrap();
        let pointer = format!("gitdir: {}\n", gitdir.display());
        std::fs::write(wt.join(".git"), &pointer).unwrap();
        assert_eq!(
            detect_under(dir.path(), &wt).as_deref(),
            Some("github.com/acme/widgets")
        );
        let padded = format!("{pointer}{}", "#".repeat(70 * 1024));
        std::fs::write(wt.join(".git"), padded).unwrap();
        assert_eq!(detect_under(dir.path(), &wt), None);
    }

    #[test]
    fn an_oversized_config_yields_no_remote() {
        let dir = tempfile::tempdir().unwrap();
        let repo = repo_with_remote(dir.path(), "Big One");
        let mut config = std::fs::read_to_string(repo.join(".git/config")).unwrap();
        config.push_str(&"# padding\n".repeat(110_000));
        std::fs::write(repo.join(".git/config"), config).unwrap();
        assert_eq!(detect_under(dir.path(), &repo).as_deref(), Some("big-one"));
    }

    #[test]
    fn push_project_keyword_ignores_blank_projects() {
        let mut keywords = vec!["agent:codex".to_string()];
        push_project_keyword(&mut keywords, Some(""));
        push_project_keyword(&mut keywords, Some("   "));
        assert_eq!(keywords, vec!["agent:codex".to_string()]);
    }

    #[test]
    fn push_project_keyword_trims_the_project() {
        let mut keywords = Vec::new();
        push_project_keyword(&mut keywords, Some(" x "));
        push_project_keyword(&mut keywords, Some("x"));
        assert_eq!(keywords, vec!["project:x".to_string()]);
    }
}
