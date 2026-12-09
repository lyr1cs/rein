//! Minimal blocking HTTP/1.1 stub for unit tests. Records every request
//! (method, path, headers, body) and answers from a queue of canned
//! `(status, body)` responses, one per connection, then exits. Used to
//! assert the exact auth header / request body our clients send without
//! touching the network.
//!
//! [`StubServer::start_with`] answers from a callback instead of a queue:
//! it is called once per request and serves until the stub is dropped.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Debug, Clone)]
pub(crate) struct StubRequest {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: String,
}

impl StubRequest {
    /// Case-insensitive header lookup.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body).unwrap_or(serde_json::Value::Null)
    }
}

pub(crate) struct StubServer {
    pub url: String,
    requests: Arc<Mutex<Vec<StubRequest>>>,
    /// Set for a handler stub: the flag its serving thread checks after each
    /// accept, and the address to connect to so that it wakes up.
    stop: Option<(Arc<AtomicBool>, SocketAddr)>,
}

impl Drop for StubServer {
    fn drop(&mut self) {
        if let Some((stop, addr)) = &self.stop {
            stop.store(true, Ordering::SeqCst);
            let _ = TcpStream::connect_timeout(addr, Duration::from_secs(1));
        }
    }
}

impl StubServer {
    /// Bind 127.0.0.1:0 and serve exactly `responses.len()` connections.
    pub fn start(responses: Vec<(u16, String)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
        let addr = listener.local_addr().expect("stub addr");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&requests);
        std::thread::spawn(move || {
            for (status, body) in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let req = read_request(&mut stream);
                recorded.lock().unwrap().push(req);
                write_response(&mut stream, status, &body);
            }
        });
        Self {
            url: format!("http://{addr}"),
            requests,
            stop: None,
        }
    }

    /// Bind 127.0.0.1:0 and answer every request with what `handler`
    /// returns for it, until the stub is dropped. The request is recorded
    /// before the handler runs.
    pub fn start_with<F>(handler: F) -> Self
    where
        F: FnMut(&StubRequest) -> (u16, String) + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub");
        let addr = listener.local_addr().expect("stub addr");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&requests);
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let mut handler = handler;
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                if stopped.load(Ordering::SeqCst) {
                    break;
                }
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let req = read_request(&mut stream);
                recorded.lock().unwrap().push(req.clone());
                let (status, body) = handler(&req);
                write_response(&mut stream, status, &body);
            }
        });
        Self {
            url: format!("http://{addr}"),
            requests,
            stop: Some((stop, addr)),
        }
    }

    pub fn requests(&self) -> Vec<StubRequest> {
        self.requests.lock().unwrap().clone()
    }
}

fn write_response(stream: &mut TcpStream, status: u16, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status} STUB\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn read_request(stream: &mut TcpStream) -> StubRequest {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        let n = match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break None,
            Ok(n) => n,
        };
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break Some(pos + 4);
        }
    };
    let head_end = head_end.unwrap_or(buf.len());
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut headers = Vec::new();
    let mut content_length = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let (k, v) = (k.trim().to_string(), v.trim().to_string());
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.parse().unwrap_or(0);
            }
            headers.push((k, v));
        }
    }
    let mut body = buf[head_end..].to_vec();
    while body.len() < content_length {
        let n = match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        body.extend_from_slice(&chunk[..n]);
    }
    StubRequest {
        method,
        path,
        headers,
        body: String::from_utf8_lossy(&body).into_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn records_headers_and_body_and_answers_in_order() {
        let stub = StubServer::start(vec![
            (200, r#"{"ok":true}"#.to_string()),
            (401, r#"{"error":"nope"}"#.to_string()),
        ]);
        let client = reqwest::Client::new();
        let r1 = client
            .post(format!("{}/v1/x", stub.url))
            .header("authorization", "Bearer k1")
            .json(&serde_json::json!({"a": 1}))
            .send()
            .await
            .unwrap();
        assert_eq!(r1.status().as_u16(), 200);
        let r2 = client
            .get(format!("{}/models", stub.url))
            .send()
            .await
            .unwrap();
        assert_eq!(r2.status().as_u16(), 401);
        let reqs = stub.requests();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].method, "POST");
        assert_eq!(reqs[0].path, "/v1/x");
        assert_eq!(reqs[0].header("Authorization"), Some("Bearer k1"));
        assert_eq!(reqs[0].json()["a"], 1);
        assert_eq!(reqs[1].method, "GET");
    }

    #[tokio::test]
    async fn a_handler_sees_each_request_and_chooses_the_answer() {
        let mut seen = 0u32;
        let stub = StubServer::start_with(move |req| {
            seen += 1;
            if req.path == "/missing" {
                (404, r#"{"error":"none"}"#.to_string())
            } else {
                let body = serde_json::json!({
                    "n": seen,
                    "method": req.method,
                    "path": req.path,
                    "auth": req.header("authorization"),
                    "echo": req.json()["a"],
                });
                (200, body.to_string())
            }
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        for n in 1..=3u32 {
            let r = client
                .post(format!("{}/v1/x", stub.url))
                .header("authorization", "Bearer k1")
                .json(&serde_json::json!({"a": n}))
                .send()
                .await
                .unwrap();
            assert_eq!(r.status().as_u16(), 200);
            let v: serde_json::Value = r.json().await.unwrap();
            assert_eq!(v["n"], n, "the handler keeps its own state");
            assert_eq!(v["method"], "POST");
            assert_eq!(v["path"], "/v1/x");
            assert_eq!(v["auth"], "Bearer k1");
            assert_eq!(v["echo"], n);
        }
        let r = client
            .get(format!("{}/missing", stub.url))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status().as_u16(), 404);
        let reqs = stub.requests();
        assert_eq!(reqs.len(), 4, "every request is recorded");
        assert_eq!(reqs[2].json()["a"], 3);
        assert_eq!(reqs[3].method, "GET");
    }

    #[test]
    fn a_dropped_handler_stub_stops_listening() {
        let stub = StubServer::start_with(|_| (200, "{}".to_string()));
        let addr = stub.url.trim_start_matches("http://").to_string();
        drop(stub);
        // The serving thread closes the listener once it notices the drop.
        let mut refused = false;
        for _ in 0..50 {
            if std::net::TcpStream::connect(&addr).is_err() {
                refused = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(refused, "the port is closed after the stub is dropped");
    }
}
