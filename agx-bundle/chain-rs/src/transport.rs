//! Length-prefixed `u32` LE Framed Transport over stdio pipes OR Unix domain sockets.
//!
//! Ported from Magnitude (`inference/engine/src/worker/transport.rs`):
//!   - `FramedWorker`: spawns persistent `agx_daemon.py` once per chain (`~0.1 ms` IPC/stage)
//!   - `SocketClient`: connects to a warm `agx-chain serve --socket <path>` daemon (`0.000s` Python boot!)

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

const MAX_FRAME_BYTES: u32 = 64 << 20;

fn send_and_recv<R: Read, W: Write>(reader: &mut R, writer: &mut W, json_payload: &str) -> Result<String, String> {
    let bytes = json_payload.as_bytes();
    if bytes.len() > MAX_FRAME_BYTES as usize {
        return Err(format!("Outgoing frame too large: {} bytes", bytes.len()));
    }
    let len_hdr = (bytes.len() as u32).to_le_bytes();
    writer
        .write_all(&len_hdr)
        .and_then(|_| writer.write_all(bytes))
        .and_then(|_| writer.flush())
        .map_err(|e| format!("Framed write failed: {}", e))?;

    let mut resp_hdr = [0u8; 4];
    reader
        .read_exact(&mut resp_hdr)
        .map_err(|e| format!("Framed header read failed: {}", e))?;
    let resp_len = u32::from_le_bytes(resp_hdr);
    if resp_len > MAX_FRAME_BYTES {
        return Err(format!("Incoming frame too large: {} bytes", resp_len));
    }
    let mut buf = vec![0u8; resp_len as usize];
    reader
        .read_exact(&mut buf)
        .map_err(|e| format!("Framed body read failed: {}", e))?;
    String::from_utf8(buf).map_err(|e| format!("Invalid UTF-8 frame: {}", e))
}

pub struct FramedWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl FramedWorker {
    pub fn spawn(python_bin: &str, daemon_py: &str) -> Result<Self, String> {
        let mut child = Command::new(python_bin)
            .arg(daemon_py)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("Failed to spawn daemon {}: {}", daemon_py, e))?;
        let stdin = child.stdin.take().ok_or("Missing daemon stdin")?;
        let stdout = child.stdout.take().ok_or("Missing daemon stdout")?;
        Ok(Self { child, stdin, stdout })
    }

    pub fn request(&mut self, json_payload: &str) -> Result<String, String> {
        send_and_recv(&mut self.stdout, &mut self.stdin, json_payload)
    }

    pub fn shutdown(mut self) -> Result<String, String> {
        let resp = self.request(r#"{"op":"shutdown"}"#);
        let _ = self.child.wait();
        resp
    }
}

impl Drop for FramedWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub struct SocketClient {
    stream: UnixStream,
}

impl SocketClient {
    pub fn connect(socket_path: &Path) -> Result<Self, String> {
        let stream = UnixStream::connect(socket_path)
            .map_err(|e| format!("Failed connecting to unix://{}: {}", socket_path.display(), e))?;
        Ok(Self { stream })
    }

    pub fn request(&mut self, json_payload: &str) -> Result<String, String> {
        let mut r = self.stream.try_clone().map_err(|e| e.to_string())?;
        send_and_recv(&mut r, &mut self.stream, json_payload)
    }
}
