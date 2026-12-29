//! The part of the sample cache that survives a restart.
//!
//! A directory with a `key` file and numbered segments. Samples are appended to
//! the newest segment by a thread of their own. When it holds half of the
//! allowed space, the next one is started and all but the last two are deleted;
//! samples used after that are written again, so what is in use stays.
//!
//! Nothing is synced: a sample that a crash cut short fails its checksum and is
//! computed again.
use crate::cache::{self, Key};
use crate::{Error, Result, err};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

/// Reading and writing at a position, in files only their owner can open.
#[cfg(unix)]
mod os {
    use std::fs::{DirBuilder, File, OpenOptions};
    use std::io::Result;
    use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
    use std::path::Path;

    pub fn read_at(f: &File, to: &mut [u8], at: u64) -> Result<()> {
        f.read_exact_at(to, at)
    }
    pub fn write_at(f: &File, from: &[u8], at: u64) -> Result<()> {
        f.write_all_at(from, at)
    }
    pub fn private_dir(dir: &Path) -> Result<()> {
        DirBuilder::new().recursive(true).mode(0o700).create(dir)
    }
    pub fn private(o: &mut OpenOptions) -> &mut OpenOptions {
        o.mode(0o600)
    }
}

/// On Windows, files get the permissions of the directory they are in.
#[cfg(windows)]
mod os {
    use std::fs::{File, OpenOptions};
    use std::io::{ErrorKind, Result};
    use std::os::windows::fs::FileExt;
    use std::path::Path;

    pub fn read_at(f: &File, mut to: &mut [u8], mut at: u64) -> Result<()> {
        while !to.is_empty() {
            match f.seek_read(to, at)? {
                0 => return Err(ErrorKind::UnexpectedEof.into()),
                n => (to, at) = (&mut to[n..], at + n as u64),
            }
        }
        Ok(())
    }
    pub fn write_at(f: &File, mut from: &[u8], mut at: u64) -> Result<()> {
        while !from.is_empty() {
            match f.seek_write(from, at)? {
                0 => return Err(ErrorKind::WriteZero.into()),
                n => (from, at) = (&from[n..], at + n as u64),
            }
        }
        Ok(())
    }
    pub fn private_dir(dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)
    }
    pub fn private(o: &mut OpenOptions) -> &mut OpenOptions {
        o
    }
}

/// changes whenever the layout does
const MAGIC: u64 = 0x31_6568_6361_636e_6d; // "mncache1"
/// magic, hash (2), seed, runs, number of values, checksum
const HEAD: usize = 7 * 8;
/// More waiting samples than this are not written: the disk cannot keep up.
const QUEUE: usize = 256;

enum Job {
    Write(Key, usize, Arc<Vec<f64>>),
    Flush(SyncSender<()>),
}

#[derive(Clone)]
struct Place {
    segment: u64,
    file: Arc<File>,
    at: u64,
    runs: usize,
    len: usize,
}

pub struct Disk {
    places: HashMap<Key, Place>,
    /// the segment being written
    current: u64,
    /// on their way to the disk
    waiting: HashSet<Key>,
    jobs: SyncSender<Job>,
    /// held as long as the cache is open
    _lock: File,
}

fn words(key: &Key, runs: usize, len: usize) -> [u64; 6] {
    [MAGIC, (key.0 >> 64) as u64, key.0 as u64, key.1, runs as u64, len as u64]
}

fn checksum(head: &[u64], values: &[f64]) -> u64 {
    let step = |h: u64, x: u64| (h ^ x).wrapping_mul(0x9e3779b97f4a7c15).rotate_left(29);
    let mut h = [1u64, 2, 3, 4];
    head.iter().for_each(|x| h[0] = step(h[0], *x));
    let mut four = values.chunks_exact(4);
    for v in &mut four {
        (0..4).for_each(|i| h[i] = step(h[i], v[i].to_bits()));
    }
    four.remainder().iter().for_each(|x| h[0] = step(h[0], x.to_bits()));
    h.into_iter().fold(0, step)
}

fn segment(dir: &Path, n: u64) -> PathBuf {
    dir.join(format!("{n}.samples"))
}

/// Numbers of the segments in the directory, oldest first.
fn segments(dir: &Path) -> Result<Vec<u64>> {
    let mut v = vec![];
    for f in std::fs::read_dir(dir)? {
        let name = f?.file_name();
        v.extend(name.to_str().and_then(|n| n.strip_suffix(".samples")).and_then(|n| n.parse::<u64>().ok()));
    }
    v.sort_unstable();
    Ok(v)
}

/// Find the samples in a segment. Returns where the intact part ends.
fn scan(n: u64, file: &Arc<File>, places: &mut HashMap<Key, Place>) -> Result<u64> {
    let end = file.metadata()?.len();
    let mut at = 0;
    let mut head = [0u8; HEAD];
    while at + HEAD as u64 <= end {
        os::read_at(file, &mut head, at)?;
        let w = |i: usize| u64::from_le_bytes(head[i * 8..][..8].try_into().unwrap());
        let next = w(5).checked_mul(8).and_then(|b| b.checked_add(at + HEAD as u64));
        let Some(next) = next.filter(|n| w(0) == MAGIC && *n <= end) else { break };
        let key = ((w(1) as u128) << 64 | w(2) as u128, w(3));
        let place = Place { segment: n, file: file.clone(), at, runs: w(4) as usize, len: w(5) as usize };
        places.insert(key, place);
        at = next;
    }
    Ok(at)
}

impl Disk {
    pub fn open(dir: &Path, limit: u64, version: u64) -> Result<(Disk, [u64; 4])> {
        let open = |e: std::io::Error| Error(format!("cannot use {}: {e}", dir.display()));
        os::private_dir(dir).map_err(open)?;
        let mut file = OpenOptions::new();
        let mut lock = os::private(file.read(true).write(true).create(true).truncate(false)).open(dir.join("key")).map_err(open)?;
        if lock.try_lock().is_err() {
            return err(format!("{} is in use by another server", dir.display()));
        }
        // The keys, the format and the program have to match, or it is of no use.
        let mut old = vec![];
        lock.read_to_end(&mut old)?;
        let old: Vec<u64> = old.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
        let mut places = HashMap::new();
        let mut found = segments(dir)?;
        let keys = match old[..] {
            [MAGIC, v, a, b, c, d] if v == version => [a, b, c, d],
            _ => {
                for n in found.drain(..) {
                    std::fs::remove_file(segment(dir, n))?;
                }
                let k = cache::random_keys()?;
                let bytes: Vec<u8> = [MAGIC, version, k[0], k[1], k[2], k[3]].iter().flat_map(|x| x.to_le_bytes()).collect();
                lock.set_len(0)?;
                os::write_at(&lock, &bytes, 0)?;
                k
            }
        };
        let (mut current, mut end) = (1, 0);
        for n in found {
            let file = Arc::new(File::open(segment(dir, n))?);
            (current, end) = (n, scan(n, &file, &mut places)?);
        }
        let writer = Writer { dir: dir.into(), limit, segment: current, file: new_file(dir, current)?, end };
        // what a crash left half written
        writer.file.set_len(end)?;
        let (jobs, inbox) = sync_channel(QUEUE);
        std::thread::spawn(move || writer.run(inbox));
        Ok((Disk { places, current, waiting: HashSet::new(), jobs, _lock: lock }, keys))
    }

    pub fn len(&self) -> usize {
        self.places.len()
    }

    /// At least `runs` runs of a sample, if there are that many.
    pub fn read(&mut self, key: &Key, runs: usize) -> Option<(usize, Vec<f64>)> {
        let p = self.places.get(key).filter(|p| p.runs >= runs)?.clone();
        let mut bytes = vec![0; HEAD + p.len * 8];
        let read = os::read_at(&p.file, &mut bytes, p.at).is_ok();
        let (head, body) = bytes.split_at(HEAD);
        let values: Vec<f64> = body.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
        let sum = u64::from_le_bytes(head[HEAD - 8..].try_into().unwrap());
        if !read || sum != checksum(&words(key, p.runs, p.len), &values) {
            self.places.remove(key);
            return None;
        }
        Some((p.runs, values))
    }

    /// Something in memory was used: make sure its copy here is not deleted soon.
    pub fn used(&mut self, key: &Key, runs: usize, values: &Arc<Vec<f64>>) {
        if self.places.get(key).is_some_and(|p| p.segment != self.current) {
            self.write(*key, runs, values);
        }
    }

    pub fn write(&mut self, key: Key, runs: usize, values: &Arc<Vec<f64>>) {
        let there = self.places.get(&key).is_some_and(|p| p.runs >= runs && p.segment == self.current);
        if !there && !self.waiting.contains(&key) && self.jobs.try_send(Job::Write(key, runs, values.clone())).is_ok() {
            self.waiting.insert(key);
        }
    }

    pub fn queue(&self) -> Queue {
        Queue(self.jobs.clone())
    }
}

pub struct Queue(SyncSender<Job>);

impl Queue {
    /// Wait until all that is queued now is written. The writing thread needs
    /// the cache, so it must not be locked meanwhile.
    pub fn flush(self) {
        let (done, wait) = sync_channel(1);
        if self.0.send(Job::Flush(done)).is_ok() {
            let _ = wait.recv();
        }
    }
}

fn new_file(dir: &Path, n: u64) -> Result<Arc<File>> {
    let mut o = OpenOptions::new();
    Ok(Arc::new(os::private(o.read(true).write(true).create(true).truncate(false)).open(segment(dir, n))?))
}

struct Writer {
    dir: PathBuf,
    limit: u64,
    segment: u64,
    file: Arc<File>,
    end: u64,
}

impl Writer {
    fn run(mut self, inbox: Receiver<Job>) {
        for job in inbox {
            match job {
                Job::Flush(done) => drop(done.send(())),
                Job::Write(key, runs, values) => {
                    if let Err(e) = self.write(key, runs, &values) {
                        eprintln!("no longer writing samples to disk: {e}");
                        cache::drop_disk();
                        return;
                    }
                }
            }
        }
    }

    fn write(&mut self, key: Key, runs: usize, values: &[f64]) -> Result<()> {
        let head = words(&key, runs, values.len());
        let sum = checksum(&head, values);
        let size = (HEAD + values.len() * 8) as u64;
        if size > self.limit / 2 {
            cache::with_disk(|d| d.waiting.remove(&key));
            return Ok(());
        }
        if self.end + size > self.limit / 2 {
            self.next_segment()?;
        }
        let bytes: Vec<u8> = head.iter().copied().chain([sum]).chain(values.iter().map(|x| x.to_bits())).flat_map(u64::to_le_bytes).collect();
        if let Err(e) = os::write_at(&self.file, &bytes, self.end) {
            let _ = self.file.set_len(self.end);
            return Err(e.into());
        }
        let place = Place { segment: self.segment, file: self.file.clone(), at: self.end, runs, len: values.len() };
        self.end += size;
        cache::with_disk(|d| {
            d.waiting.remove(&key);
            d.places.insert(key, place);
        });
        Ok(())
    }

    fn next_segment(&mut self) -> Result<()> {
        let last = self.segment;
        self.segment += 1;
        self.file = new_file(&self.dir, self.segment)?;
        self.end = 0;
        cache::with_disk(|d| {
            d.current = last + 1;
            d.places.retain(|_, p| p.segment >= last);
        });
        for n in segments(&self.dir)?.into_iter().filter(|n| *n < last) {
            match std::fs::remove_file(segment(&self.dir, n)) {
                Err(e) if e.kind() != ErrorKind::NotFound => return Err(e.into()),
                _ => {}
            }
        }
        Ok(())
    }
}
