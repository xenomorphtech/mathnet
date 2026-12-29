//! In a file of its own because the cache belongs to the whole process.
use mathnet::cache::{self, Key};

#[test]
fn stays_within_its_space_and_keeps_what_is_used() {
    let dir = std::env::temp_dir().join(format!("mathnet-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    const LIMIT: u64 = 1 << 20;
    let sample = |k: u128| (0..1000).map(|i| (k * 1000 + i) as f64).collect::<Vec<f64>>();
    let key = |k: u128| -> Key { (k << 70 | k, 5) };
    let get = |k: u128, runs: usize| cache::lock().as_mut().unwrap().get(&key(k), runs);
    let used = || std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().metadata().unwrap().len()).sum::<u64>();

    // so little memory that nearly everything has to come from the disk
    cache::set_limit(20_000);
    assert_eq!(cache::open_disk(&dir, LIMIT, 1).unwrap(), 0);
    assert!(cache::open_disk(&dir, LIMIT, 1).is_err(), "in use");
    for k in 0..600 {
        cache::lock().as_mut().unwrap().put(key(k), 1000, sample(k), k % 10 != 9);
        cache::flush();
        assert!(used() <= LIMIT + 100, "{}", used());
        if k % 20 == 0 {
            // used all the time, so never dropped
            assert_eq!(*get(0, 1000).unwrap(), sample(0), "{k}");
            cache::flush();
        }
    }
    assert_eq!(*get(590, 500).unwrap(), sample(590), "a longer sample will do");
    assert!(get(590, 1001).is_none(), "a shorter one will not");
    assert!(get(300, 1000).is_none(), "long unused");
    assert!(get(589, 1000).is_none(), "quick to compute, so not worth a file");

    // reopened, with an unfinished write at the end
    cache::flush();
    cache::set_limit(20_000);
    let newest = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).filter(|p| p.extension().is_some());
    let newest = newest.max_by_key(|p| p.file_stem().unwrap().to_str().unwrap().parse::<u64>().unwrap()).unwrap();
    let mut bytes = std::fs::read(&newest).unwrap();
    bytes.extend_from_within(..5000);
    std::fs::write(&newest, bytes).unwrap();
    let found = cache::open_disk(&dir, LIMIT, 1).unwrap();
    assert!((60..=130).contains(&found), "{found}");
    assert_eq!(*get(0, 1000).unwrap(), sample(0));
    assert_eq!(*get(598, 1000).unwrap(), sample(598));
    cache::lock().as_mut().unwrap().put(key(1000), 1000, sample(1000), true);
    cache::flush();
    cache::set_limit(20_000);
    cache::open_disk(&dir, LIMIT, 1).unwrap();
    assert_eq!(*get(1000, 1000).unwrap(), sample(1000), "written after the repair");
    cache::set_limit(0);
    std::fs::remove_dir_all(&dir).unwrap();
}
