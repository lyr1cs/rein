//! Which project a memory belongs to, derived from the git checkout a hook
//! or command ran in. Stored as a `project:<id>` keyword next to the
//! existing `agent:<label>` keyword.

use std::path::{Path, PathBuf};

pub const AGENT_KEYWORD_PREFIX: &str = "agent:";
pub const PROJECT_KEYWORD_PREFIX: &str = "project:";

const MAX_PROJECT_CHARS: usize = 120;
const MAX_ANCESTOR_DEPTH: usize = 40;

/// True for the keywords that say who wrote a memory and where.
pub fn is_provenance_keyword(keyword: &str) -> bool {
    keyword.starts_with(AGENT_KEYWORD_PREFIX) || keyword.starts_with(PROJECT_KEYWORD_PREFIX)
}

pub fn project_keyword(project: &str) -> String {
    format!("{PROJECT_KEYWORD_PREFIX}{project}")
}

/// Append the project keyword unless it is blank or already present.
pub fn push_project_keyword(keywords: &mut Vec<String>, project: Option<&str>) {
    let Some(project) = project else { return };
    if project.trim().is_empty() {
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

/// Reduce a git remote URL to `host/owner/repo`. Query strings, fragments,
/// credentials and ports are dropped. Local paths return `None` so no
/// filesystem path is stored.
pub fn normalize_remote_url(url: &str) -> Option<String> {
    let url = url.split(['?', '#']).next().unwrap_or("").trim();
    if url.is_empty() {
        return None;
    }
    let (rest, had_scheme) = match url.split_once("://") {
        Some((scheme, rest)) => {
            if scheme.eq_ignore_ascii_case("file") {
                return None;
            }
            (rest, true)
        }
        None => (url, false),
    };
    // Everything up to the last `@` is user info. It goes before the host and
    // path are told apart, so a password holding `/` or `:` cannot end up in
    // either of them.
    let (rest, had_user) = match rest.rsplit_once('@') {
        Some((user, rest)) => {
            if !had_scheme && user.contains('/') {
                // A local path that happens to contain `@`.
                return None;
            }
            (rest, true)
        }
        None => (rest, false),
    };
    let (host, path) = if had_scheme {
        let (authority, path) = rest.split_once('/')?;
        let host = authority
            .split_once(':')
            .map_or(authority, |(host, _port)| host);
        (host, path)
    } else {
        // scp-style `user@host:owner/repo`; anything else is a local path.
        let (host, path) = rest.split_once(':')?;
        if host.contains('/') || (!had_user && !host.contains('.')) {
            return None;
        }
        (host, path)
    };
    if host.is_empty() {
        return None;
    }
    let path = path.trim_matches('/');
    let path = path.strip_suffix(".git").unwrap_or(path);
    if path.is_empty() {
        return None;
    }
    sanitize(&format!("{host}/{path}"))
}

/// The checkout containing `start`: the directory holding the `.git` entry,
/// and the shared git directory that entry leads to.
fn find_repo(start: &Path) -> Option<(PathBuf, PathBuf)> {
    for dir in start.ancestors().take(MAX_ANCESTOR_DEPTH) {
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            return Some((dir.to_path_buf(), dot_git));
        }
        if dot_git.is_file() {
            let text = std::fs::read_to_string(&dot_git).ok()?;
            let target = text.lines().next()?.strip_prefix("gitdir:")?.trim();
            let git_dir = if Path::new(target).is_absolute() {
                PathBuf::from(target)
            } else {
                dir.join(target)
            };
            let shared = match std::fs::read_to_string(git_dir.join("commondir")) {
                Ok(common) => git_dir.join(common.trim()),
                Err(_) => git_dir,
            };
            return Some((dir.to_path_buf(), shared));
        }
    }
    None
}

fn origin_url(config_text: &str) -> Option<String> {
    let mut in_origin = false;
    for line in config_text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_origin = line.replace(' ', "") == "[remote\"origin\"]";
            continue;
        }
        if !in_origin {
            continue;
        }
        if let Some((key, value)) = line.split_once('=') {
            if key.trim() == "url" {
                return Some(value.trim().to_string());
            }
        }
    }
    None
}

fn same_dir(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// `detect_project` with the home directory passed in. A checkout rooted at
/// the home directory is not a project: it would claim every directory below
/// it, and its name is the account name.
fn detect_project_with_home(start: &Path, home: Option<&Path>) -> Option<String> {
    let (root, git_dir) = find_repo(start)?;
    if home.is_some_and(|home| same_dir(&root, home)) {
        return None;
    }
    if let Some(project) = std::fs::read_to_string(git_dir.join("config"))
        .ok()
        .and_then(|text| origin_url(&text))
        .and_then(|url| normalize_remote_url(&url))
    {
        return Some(project);
    }
    let root = root.canonicalize().unwrap_or(root);
    sanitize(root.file_name()?.to_str()?)
}

/// Identify the project for a directory inside a git checkout.
pub fn detect_project(start: &Path) -> Option<String> {
    let home = std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(PathBuf::from);
    detect_project_with_home(start, home.as_deref())
}

/// The project for a hook payload, from its `cwd` field. Only an absolute
/// `cwd` is used, so the answer never depends on this process's own
/// working directory.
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
            detect_project(&nested).as_deref(),
            Some("github.com/acme/widgets")
        );
    }

    #[test]
    fn falls_back_to_repo_directory_name_without_a_remote() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("My Notes");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::write(repo.join(".git/config"), "[core]\n\tbare = false\n").unwrap();
        assert_eq!(detect_project(&repo).as_deref(), Some("my-notes"));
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
            detect_project(&wt).as_deref(),
            Some("github.com/acme/widgets")
        );
    }

    #[test]
    fn no_repository_means_no_project() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(detect_project(dir.path()), None);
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
    fn an_at_sign_only_in_the_path_does_not_keep_the_prefix() {
        let got = normalize_remote_url("https://github.com/acme/widgets@v2");
        assert!(!got
            .as_deref()
            .unwrap_or("")
            .contains("github.com/acme/widgets@"));
        assert_eq!(got, None);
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
        let (_dir, home, sub) = home_repo_with_remote();
        assert_eq!(detect_project_with_home(&sub, Some(&home)), None);
        assert_eq!(detect_project_with_home(&home, Some(&home)), None);
    }

    #[test]
    fn a_repository_elsewhere_than_home_is_still_a_project() {
        let (dir, _home, sub) = home_repo_with_remote();
        assert_eq!(
            detect_project_with_home(&sub, None).as_deref(),
            Some("github.com/acme/dotfiles")
        );
        let other = dir.path().join("other-home");
        std::fs::create_dir_all(&other).unwrap();
        assert_eq!(
            detect_project_with_home(&sub, Some(&other)).as_deref(),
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
            detect_project_with_home(&wt.join("src"), None).as_deref(),
            Some("feature-tree")
        );
    }

    #[test]
    fn hook_project_requires_a_non_empty_absolute_cwd() {
        assert_eq!(hook_project(r#"{"cwd": ""}"#), None);
        assert_eq!(hook_project(r#"{"cwd": "relative/dir"}"#), None);
        assert_eq!(hook_project(r#"{"cwd": "."}"#), None);
        // Relative to the package root cargo runs tests from, this reaches the
        // checkout holding this crate, so it only passes when relative paths
        // are refused outright.
        assert_eq!(hook_project(r#"{"cwd": "../.."}"#), None);
    }

    #[test]
    fn push_project_keyword_ignores_blank_projects() {
        let mut keywords = vec!["agent:codex".to_string()];
        push_project_keyword(&mut keywords, Some(""));
        push_project_keyword(&mut keywords, Some("   "));
        assert_eq!(keywords, vec!["agent:codex".to_string()]);
    }
}
