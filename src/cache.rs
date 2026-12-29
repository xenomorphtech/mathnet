//! Samples that were already drawn, by what was computed.
//!
//! A node's content hash covers its whole formula down to the inputs, but no
//! names of formulas. So whatever changes above a node, its samples stay valid,
//! and nothing ever has to be invalidated.
//!
//! What is kept: the first time a node is computed, only its hash is noted. If
//! it is needed again, the topmost such nodes are stored (nothing below them is
//! needed any more), unless recomputing them is about as cheap as copying.
//!
//! Samples that took a while are also written to disk; see `disk`.
use crate::Result;
use crate::disk::Disk;
use std::collections::{HashMap, HashSet};

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// content hash and seed
pub type Key = (u128, u64);

struct Entry {
    /// run by run; a sample of n runs is also the start of any longer one
    values: Arc<Vec<f64>>,
    runs: usize,
    used: u64,
}

pub struct Cache {
    entries: HashMap<Key, Entry>,
    seen: HashSet<Key>,
    bytes: usize,
    limit: usize,
    clock: u64,
    disk: Option<Disk>,
}

const SEEN_MAX: usize = 4 << 20;
/// bookkeeping per entry
const EXTRA: usize = 256;

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

/// The process-wide cache. `None` if it is switched off.
pub fn lock() -> MutexGuard<'static, Option<Cache>> {
    CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Start with an empty cache of at most this many bytes; 0 switches it off.
pub fn set_limit(limit: usize) {
    *lock() = (limit > 0).then(|| Cache {
        entries: HashMap::new(),
        seen: HashSet::new(),
        bytes: 0,
        limit,
        clock: 0,
        disk: None,
    });
}

/// Keys for content hashes. They are random and private, so nobody can prepare
/// two formulas with the same hash and pass off the samples of one as those of
/// the other.
static KEYS: OnceLock<[u64; 4]> = OnceLock::new();

pub(crate) fn hash_keys() -> &'static [u64; 4] {
    KEYS.get_or_init(|| random_keys().expect("no random numbers from the system"))
}

pub(crate) fn random_keys() -> std::io::Result<[u64; 4]> {
    let mut b = [0u8; 32];
    #[cfg(unix)]
    std::io::Read::read_exact(&mut std::fs::File::open("/dev/urandom")?, &mut b)?;
    #[cfg(windows)]
    getrandom::fill(&mut b)?;
    Ok(std::array::from_fn(|i| u64::from_le_bytes(b[i * 8..][..8].try_into().unwrap())))
}

/// Also keep samples in this directory, using at most this many bytes, and use
/// what is there. Has to come before any network is loaded, since it decides
/// how content is hashed. `version` stands for the program: samples made by
/// another one are dropped.
pub fn open_disk(dir: &Path, limit: u64, version: u64) -> Result<usize> {
    let (disk, keys) = Disk::open(dir, limit, version)?;
    if *KEYS.get_or_init(|| keys) != keys {
        return crate::err("the disk cache has to be opened before any network");
    }
    let found = disk.len();
    if let Some(c) = lock().as_mut() {
        c.disk = Some(disk);
    }
    Ok(found)
}

/// Wait until everything handed to the disk so far is written.
pub fn flush() {
    let queue = lock().as_ref().and_then(|c| c.disk.as_ref()).map(|d| d.queue());
    if let Some(q) = queue {
        q.flush();
    }
}

/// Called by the thread that writes to the disk.
pub(crate) fn with_disk<T>(f: impl FnOnce(&mut Disk) -> T) -> Option<T> {
    lock().as_mut().and_then(|c| c.disk.as_mut()).map(f)
}

/// The cache no longer has a disk to write to.
pub(crate) fn drop_disk() {
    if let Some(c) = lock().as_mut() {
        c.disk = None;
    }
}

impl Cache {
    pub fn limit(&self) -> usize {
        self.limit
    }

    pub fn get(&mut self, key: &Key, runs: usize) -> Option<Arc<Vec<f64>>> {
        if let Some(e) = self.entries.get_mut(key).filter(|e| e.runs >= runs) {
            self.clock += 1;
            e.used = self.clock;
            if let Some(d) = &mut self.disk {
                d.used(key, e.runs, &e.values);
            }
            return Some(e.values.clone());
        }
        let (runs, values) = self.disk.as_mut()?.read(key, runs)?;
        let values = self.keep(*key, runs, values);
        self.disk.as_mut()?.used(key, runs, &values);
        Some(values)
    }

    pub fn was_seen(&self, key: &Key) -> bool {
        self.seen.contains(key)
    }

    pub fn note(&mut self, keys: impl Iterator<Item = Key>) {
        if self.seen.len() > SEEN_MAX {
            self.seen.clear();
        }
        self.seen.extend(keys);
    }

    /// `slow` if computing it takes much longer than reading it from a disk.
    pub fn put(&mut self, key: Key, runs: usize, values: Vec<f64>, slow: bool) {
        let values = self.keep(key, runs, values);
        if slow && let Some(d) = &mut self.disk {
            d.write(key, runs, &values);
        }
    }

    fn keep(&mut self, key: Key, runs: usize, values: Vec<f64>) -> Arc<Vec<f64>> {
        let values = Arc::new(values);
        let size = |values: &Vec<f64>| values.len() * 8 + EXTRA;
        if size(&values) > self.limit || self.entries.get(&key).is_some_and(|e| e.runs >= runs) {
            return values;
        }
        self.clock += 1;
        self.bytes += size(&values);
        let new = Entry { values: values.clone(), runs, used: self.clock };
        if let Some(old) = self.entries.insert(key, new) {
            self.bytes -= size(&old.values);
        }
        if self.bytes > self.limit {
            // drop the least recently used, with some room to spare
            let mut old: Vec<(u64, Key)> = self.entries.iter().map(|(k, e)| (e.used, *k)).collect();
            old.sort_unstable();
            for (_, k) in old {
                if self.bytes <= self.limit / 8 * 7 {
                    break;
                }
                self.bytes -= size(&self.entries.remove(&k).unwrap().values);
            }
        }
        values
    }

    /// Entries and bytes in use.
    pub fn usage(&self) -> (usize, usize) {
        (self.entries.len(), self.bytes)
    }
}
