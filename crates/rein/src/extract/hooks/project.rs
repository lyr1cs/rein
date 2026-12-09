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

/// Append the project keyword unless it is already present.
pub fn push_project_keyword(keywords: &mut Vec<String>, project: Option<&str>) {
    let Some(project) = project else { return };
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

/// Reduce a git remote URL to `host/owner/repo`. Credentials and ports are
/// dropped. Local paths return `None` so no filesystem path is stored.
pub fn normalize_remote_url(url: &str) -> Option<String> {
    let url = url.trim();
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
    let (authority, path) = if had_scheme {
        match rest.split_once('/') {
            Some((authority, path)) => (authority, path),
            None => return None,
        }
    } else {
        // scp-style `user@host:owner/repo`; anything else is a local path.
        let (authority, path) = rest.split_once(':')?;
        if authority.contains('/') || (!authority.contains('@') && !authority.contains('.')) {
            return None;
        }
        (authority, path)
    };
    let host = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    let host = if had_scheme {
        host.split_once(':').map_or(host, |(host, _port)| host)
    } else {
        host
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

/// The shared git directory for the checkout containing `start`.
fn find_git_dir(start: &Path) -> Option<PathBuf> {
    for dir in start.ancestors().take(MAX_ANCESTOR_DEPTH) {
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            return Some(dot_git);
        }
        if dot_git.is_file() {
            let text = std::fs::read_to_string(&dot_git).ok()?;
            let target = text.lines().next()?.strip_prefix("gitdir:")?.trim();
            let git_dir = if Path::new(target).is_absolute() {
                PathBuf::from(target)
            } else {
                dir.join(target)
            };
            if let Ok(common) = std::fs::read_to_string(git_dir.join("commondir")) {
                return Some(git_dir.join(common.trim()));
            }
            return Some(git_dir);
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

/// Identify the project for a directory inside a git checkout.
pub fn detect_project(start: &Path) -> Option<String> {
    let git_dir = find_git_dir(start)?;
    if let Some(project) = std::fs::read_to_string(git_dir.join("config"))
        .ok()
        .and_then(|text| origin_url(&text))
        .and_then(|url| normalize_remote_url(&url))
    {
        return Some(project);
    }
    let root = git_dir.canonicalize().unwrap_or(git_dir);
    let name = root.parent()?.file_name()?.to_str()?.to_string();
    sanitize(&name)
}

/// The project for a hook payload, from its `cwd` field.
pub fn hook_project(input: &str) -> Option<String> {
    let json: serde_json::Value = serde_json::from_str(input).ok()?;
    let cwd = json.get("cwd")?.as_str()?;
    detect_project(Path::new(cwd))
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
}
