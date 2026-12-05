//! The inference link: the frames a request replica's driver and its other ranks exchange.
//!
//! The driver (a replica's first rank) owns the HTTP clients; the other ranks of the replica own
//! nothing but their engine. One round is one frame each way: the driver sends the round's
//! commands and every follower answers with the round's reports. Nothing here is a barrier --
//! the engine's own step gate already agrees the phase, so a command that arrives a round late
//! is applied a round late.
//!
//! The sockets are the step channel's (`crate::step_channel`): a private directory, the run
//! token, the same user, and frames that carry a kind, a sequence number and a status. A driver
//! never blocks on one follower: each has its own outbox, which is written as that socket takes
//! it, so one slow rank cannot stop the others' reports from being read.

use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

use pyo3::prelude::*;

use crate::step_channel::frame::{Frame, Header};
use crate::step_channel::socket::Peer;
use crate::step_channel::{io_error, wait_frame};

/// The round's commands, driver to follower.
pub(crate) const COMMAND: u8 = 2;
/// The round's reports, follower to driver.
pub(crate) const REPORT: u8 = 3;
/// The driver is closing: the follower must not step again. Its payload is the reason, empty
/// for an orderly stop. A round's `Command::Shutdown` is not this: that one still steps, and the
/// engine's own gate carries the stop to every rank.
pub(crate) const CLOSING: u8 = 4;

/// A peer that reads none of its frames for this long has failed.
const WRITE_TIMEOUT: Duration = Duration::from_secs(120);

/// The end of the link this rank holds.
pub(crate) enum Link {
    /// One rank: nothing crosses a socket.
    Alone,
    /// The replica's first rank, which owns every follower's socket.
    Driver(Driver),
    /// A rank that receives its commands from the driver.
    Follower(Follower),
}

/// One frame queued for one follower: `outbox[written..]` is what the socket has not taken.
pub(crate) struct Outbox {
    bytes: Vec<u8>,
    written: usize,
    /// Since when the socket has taken none of the outbox.
    stalled: Option<Instant>,
}

impl Outbox {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            written: 0,
            stalled: None,
        }
    }

    fn queue(&mut self, header: Header, payload: &[u8]) {
        self.bytes.extend_from_slice(&header.lead(payload.len()));
        self.bytes.extend_from_slice(payload);
    }

    fn pending(&self) -> bool {
        self.written < self.bytes.len()
    }

    /// Write as much as the socket takes now, without blocking.
    fn flush(&mut self, peer: &Peer) -> Result<(), String> {
        let fd = peer.stream.as_raw_fd();
        while self.pending() {
            let rest = &self.bytes[self.written..];
            // SAFETY: send reads at most rest.len() bytes from rest.
            let count = unsafe {
                libc::send(
                    fd,
                    rest.as_ptr() as *const libc::c_void,
                    rest.len(),
                    libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
                )
            };
            if count < 0 {
                let error = std::io::Error::last_os_error();
                match error.kind() {
                    std::io::ErrorKind::Interrupted => continue,
                    std::io::ErrorKind::WouldBlock => break,
                    _ => {
                        return Err(format!(
                            "sending to rank {} failed: {error}",
                            peer.rank
                        ));
                    }
                }
            }
            if count == 0 {
                break;
            }
            self.written += count as usize;
            self.stalled = None;
        }
        if !self.pending() {
            self.bytes.clear();
            self.written = 0;
            return Ok(());
        }
        if self.written >= 1 << 20 {
            self.bytes.drain(..self.written);
            self.written = 0;
        }
        let since = *self.stalled.get_or_insert_with(Instant::now);
        if since.elapsed() >= WRITE_TIMEOUT {
            return Err(format!(
                "rank {} read none of its commands for {} s",
                peer.rank,
                WRITE_TIMEOUT.as_secs()
            ));
        }
        Ok(())
    }
}

/// The replica's first rank: one socket per follower, each with its own outbox.
pub(crate) struct Driver {
    peers: Vec<Peer>,
    boxes: Vec<Outbox>,
    seq: u64,
}

impl Driver {
    pub(crate) fn new(peers: Vec<Peer>) -> Self {
        let boxes = peers.iter().map(|_| Outbox::new()).collect();
        Self {
            peers,
            boxes,
            seq: 0,
        }
    }

    /// The ranks this driver writes to.
    pub(crate) fn followers(&self) -> impl Iterator<Item = u16> + '_ {
        self.peers.iter().map(|peer| peer.rank)
    }

    /// Queue one frame for the follower of `rank`; `flush` writes it.
    pub(crate) fn send(&mut self, rank: u16, kind: u8, payload: &[u8]) -> Result<(), String> {
        let index = self
            .peers
            .iter()
            .position(|peer| peer.rank == rank)
            .ok_or_else(|| format!("rank {rank} is not a follower of this replica"))?;
        self.seq += 1;
        let header = Header {
            kind,
            rank: 0,
            status: 0,
            seq: self.seq,
        };
        self.boxes[index].queue(header, payload);
        Ok(())
    }

    /// Write what the followers' sockets take now.
    pub(crate) fn flush(&mut self) -> Result<(), String> {
        for (peer, outbox) in self.peers.iter().zip(self.boxes.iter_mut()) {
            outbox.flush(peer)?;
        }
        Ok(())
    }

    /// Tell every follower that the driver is closing, and why.
    pub(crate) fn closing(&mut self, error: Option<&str>) -> Result<(), String> {
        let payload = error.unwrap_or_default().as_bytes();
        self.seq += 1;
        let header = Header {
            kind: CLOSING,
            rank: 0,
            status: 0,
            seq: self.seq,
        };
        for outbox in &mut self.boxes {
            outbox.queue(header, payload);
        }
        self.flush()
    }

    /// One frame from every follower: the round's reports, in follower order.
    ///
    /// The step gate synchronises the ranks, so a follower's report follows its step by
    /// microseconds; `deadline` only covers a follower that has failed.
    pub(crate) fn exchange(
        &mut self,
        py: Python<'_>,
        deadline: Instant,
        what: &str,
    ) -> Result<(Vec<Vec<u8>>, Option<String>), String> {
        let mut payloads: Vec<Option<Vec<u8>>> = (0..self.peers.len()).map(|_| None).collect();
        let mut waiting = self.peers.len();
        let mut closing = None;
        while waiting > 0 {
            let mut progressed = false;
            for (index, peer) in self.peers.iter_mut().enumerate() {
                if payloads[index].is_some() {
                    continue;
                }
                let frame: Option<Frame> = match peer.try_frame() {
                    Ok(frame) => frame,
                    Err(error) => {
                        return Err(format!(
                            "reading {what} from rank {}: {error}",
                            peer.rank
                        ));
                    }
                };
                let Some(frame) = frame else { continue };
                if frame.header.kind == CLOSING {
                    // The follower stopped on its own account: its reason is the round's.
                    payloads[index] = Some(Vec::new());
                    waiting -= 1;
                    progressed = true;
                    closing = Some(String::from_utf8_lossy(&frame.payload).into_owned());
                    continue;
                }
                if frame.header.kind != REPORT {
                    return Err(format!(
                        "inference protocol error: rank {} sent frame kind {} where a report \
                         was due",
                        peer.rank, frame.header.kind
                    ));
                }
                payloads[index] = Some(frame.payload);
                waiting -= 1;
                progressed = true;
            }
            if waiting == 0 {
                break;
            }
            if Instant::now() >= deadline {
                let missing: Vec<String> = self
                    .peers
                    .iter()
                    .zip(&payloads)
                    .filter(|(_, payload)| payload.is_none())
                    .map(|(peer, _)| peer.rank.to_string())
                    .collect();
                return Err(format!(
                    "ranks {} sent no {what} before the deadline",
                    missing.join(", ")
                ));
            }
            if !progressed {
                py.detach(|| std::thread::sleep(Duration::from_micros(50)));
                py.check_signals().map_err(|error| error.to_string())?;
            }
        }
        Ok((
            payloads
                .into_iter()
                .map(|payload| payload.unwrap_or_default())
                .collect(),
            closing,
        ))
    }

    pub(crate) fn close(&mut self) {
        for peer in &self.peers {
            let _ = peer.stream.shutdown(std::net::Shutdown::Both);
        }
    }
}

/// A rank that receives its commands from the driver and answers with its reports.
pub(crate) struct Follower {
    peer: Peer,
    seq: u64,
}

impl Follower {
    pub(crate) fn new(peer: Peer) -> Self {
        Self { peer, seq: 0 }
    }

    /// Everything the driver has sent: one frame waited for, then every frame that has arrived.
    ///
    /// Draining rather than reading exactly one is what makes a close safe: a follower that read
    /// only one frame a round could read a stale one and step after the driver had stopped.
    pub(crate) fn drain(&mut self, py: Python<'_>) -> Result<(Vec<Vec<u8>>, Option<String>), String> {
        let first = wait_frame(py, &mut self.peer, None, "the round's commands")
            .map_err(|error| error.to_string())?;
        let mut frames = vec![first];
        loop {
            match self.peer.try_frame() {
                Ok(Some(frame)) => frames.push(frame),
                Ok(None) => break,
                // The driver wrote its last frame and closed: what it sent is still the answer.
                Err(_) => break,
            }
        }
        let mut commands = Vec::new();
        let mut closing = None;
        for frame in frames {
            match frame.header.kind {
                COMMAND => commands.push(frame.payload),
                CLOSING => {
                    let text = String::from_utf8_lossy(&frame.payload).into_owned();
                    closing = Some(text);
                    break;
                }
                kind => {
                    return Err(format!(
                        "inference protocol error: the driver sent frame kind {kind}"
                    ));
                }
            }
        }
        Ok((commands, closing))
    }

    /// Send the round's reports to the driver.
    pub(crate) fn send(&mut self, payload: &[u8]) -> Result<(), String> {
        self.seq += 1;
        let header = Header {
            kind: REPORT,
            rank: self.peer.rank,
            status: 0,
            seq: self.seq,
        };
        self.peer
            .send(header, &[payload], Instant::now() + WRITE_TIMEOUT)
            .map_err(|error| io_error("sending reports to the driver".into(), error).to_string())
    }

    /// Tell the driver why this rank is stopping, before the socket goes: without it the
    /// driver reports a closed connection instead of the failure that closed it.
    pub(crate) fn closing(&mut self, error: Option<&str>) -> Result<(), String> {
        self.seq += 1;
        let header = Header {
            kind: CLOSING,
            rank: self.peer.rank,
            status: 0,
            seq: self.seq,
        };
        self.peer
            .send(
                header,
                &[error.unwrap_or_default().as_bytes()],
                Instant::now() + WRITE_TIMEOUT,
            )
            .map_err(|error| io_error("sending the close to the driver".into(), error).to_string())
    }

    pub(crate) fn close(&mut self) {
        let _ = self.peer.stream.shutdown(std::net::Shutdown::Both);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixStream;

    fn pair() -> (Driver, Follower) {
        let (driver_end, follower_end) = UnixStream::pair().unwrap();
        let driver = Driver::new(vec![Peer::new(driver_end, 1, 0).unwrap()]);
        let follower = Follower::new(Peer::new(follower_end, 0, 0).unwrap());
        (driver, follower)
    }

    #[test]
    fn a_round_is_one_frame_each_way() {
        let (mut driver, mut follower) = pair();
        let deadline = Instant::now() + Duration::from_secs(5);
        driver.send(1, COMMAND, b"admit").unwrap();
        driver.flush().unwrap();
        Python::attach(|py| {
            let (frames, closing) = follower.drain(py).unwrap();
            assert_eq!(frames, vec![b"admit".to_vec()]);
            assert!(closing.is_none());
            follower.send(b"tokens").unwrap();
            let (reports, closed) = driver.exchange(py, deadline, "reports").unwrap();
            assert_eq!(reports, vec![b"tokens".to_vec()]);
            assert!(closed.is_none());
        });
    }

    #[test]
    fn the_outbox_never_blocks_and_keeps_frames_whole() {
        let (driver_end, follower_end) = UnixStream::pair().unwrap();
        let mut driver = Driver::new(vec![Peer::new(driver_end, 1, 0).unwrap()]);
        let large = vec![7u8; 8 << 20];
        driver.send(1, COMMAND, &large).unwrap();
        driver.send(1, COMMAND, b"small").unwrap();
        // The other end reads nothing yet: the flush writes what the socket takes and returns.
        let started = Instant::now();
        driver.flush().unwrap();
        assert!(started.elapsed() < Duration::from_secs(1));
        let mut reader = Peer::new(follower_end, 0, 0).unwrap();
        let mut frames = Vec::new();
        while frames.len() < 2 {
            driver.flush().unwrap();
            if let Ok(Some(frame)) = reader.try_frame() {
                frames.push(frame);
            }
        }
        assert_eq!(
            (frames[0].header.seq, frames[0].payload.len()),
            (1, large.len())
        );
        assert_eq!(
            (frames[1].header.seq, &frames[1].payload[..]),
            (2, &b"small"[..])
        );
    }

    /// A follower that stops on its own account tells the driver why: the driver reports the
    /// reason instead of a closed connection, which names nothing.
    #[test]
    fn a_follower_tells_the_driver_why_it_stopped() {
        let (mut driver, mut follower) = pair();
        let deadline = Instant::now() + Duration::from_secs(5);
        driver.send(1, COMMAND, b"step").unwrap();
        driver.flush().unwrap();
        follower.closing(Some("the replica's engine failed")).unwrap();
        Python::attach(|py| {
            let (reports, closing) = driver.exchange(py, deadline, "reports").unwrap();
            assert!(reports.iter().all(Vec::is_empty));
            assert_eq!(closing.as_deref(), Some("the replica's engine failed"));
        });
    }

    #[test]
    fn closing_reaches_a_follower_that_is_one_round_behind() {
        let (mut driver, mut follower) = pair();
        driver.send(1, COMMAND, b"stale").unwrap();
        driver.flush().unwrap();
        driver.closing(Some("the frontend failed")).unwrap();
        Python::attach(|py| {
            // One wait returns the stale round's frame; the drain takes the close with it, so a
            // follower never steps on a round the driver has already left.
            let (frames, closing) = follower.drain(py).unwrap();
            assert_eq!(frames, vec![b"stale".to_vec()]);
            assert_eq!(closing.as_deref(), Some("the frontend failed"));
        });
    }

    #[test]
    fn a_rank_that_is_not_a_follower_is_named() {
        let (mut driver, _follower) = pair();
        let error = driver.send(7, COMMAND, b"").unwrap_err();
        assert!(error.contains("rank 7 is not a follower"));
    }
}
