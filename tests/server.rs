//! Runs the real program: commands must behave the same with and without a server.
#![cfg(unix)]
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_mathnet");

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}
fn run(d: &Path, args: &[&str]) -> Output {
    Command::new(BIN).current_dir(d).args(args).env_remove("MATHNET").env_remove("MATHNET_AGENT").output().unwrap()
}
fn text(o: &Output) -> String {
    format!("{:?} {}{}", o.status.code(), String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}
fn start(d: &Path) -> Server {
    let mut c = Command::new(BIN).current_dir(d).arg("serve").env_remove("MATHNET").stdout(Stdio::piped()).spawn().unwrap();
    let mut line = String::new();
    BufReader::new(c.stdout.take().unwrap()).read_line(&mut line).unwrap();
    assert!(line.starts_with("serving"), "{line}");
    Server(c)
}

const SRC: &str = "def sq(v) = v * v\ninput x ~ uniform(0, 1)\nlet y = sq(x) + 1\ncontract y: always y >= 1\n";

#[test]
fn same_answers_with_and_without() {
    let steps: Vec<Vec<&str>> = vec![
        vec!["prove", "src.mn", "--agent", "ann"],
        vec!["propose", "-e", "let z = y * 2\ncontract z: always z > 2.5"],
        vec!["propose", "-e", "let ok = y * 3\ncontract ok: always ok >= 3"],
        vec!["test", "--promote"],
        vec!["prove", "-e", "let w = z\ncontract w: w > 0"],
        vec!["probe", "always y == 5 with x = 2", "always y < 3 with x in 0..2 step 0.5"],
        vec!["probe", "--queue", "always y > 0"],
        vec!["work"],
        vec!["probes", "--json"],
        vec!["observe", "y", "[y, x]", "--with", "x ~ uniform(1, 2)"],
        vec!["render", "z", "--with", "x = 1", "-o", "z.svg"],
        vec!["audit", "--seed", "4"],
        vec!["show", "y"],
        vec!["show", "sq"],
        vec!["list"],
        vec!["show", "nope", "--json"],
    ];
    let (a, b) = (dir("direct"), dir("served"));
    for d in [&a, &b] {
        std::fs::write(d.join("src.mn"), SRC).unwrap();
        assert!(run(d, &["init"]).status.success());
    }
    let _server = start(&b);
    for s in &steps {
        assert_eq!(text(&run(&a, s)), text(&run(&b, s)), "{s:?}");
    }
    let svg = |d: &Path| std::fs::read_to_string(d.join("z.svg")).unwrap();
    assert_eq!(svg(&a).matches("<rect").count(), svg(&b).matches("<rect").count());
    assert!(text(&run(&b, &["show", "y"])).contains("by ann"));
}

#[test]
fn server_notices_changes_and_recovers() {
    let d = dir("recover");
    run(&d, &["init"]);
    let server = start(&d);
    assert!(text(&run(&d, &["serve"])).contains("already running"));
    // someone writes to the file without going through the server
    let mut direct = mathnet::store::Store::open(&d.join("network.mnet")).unwrap();
    direct.commit("t", mathnet::store::Mode::Propose, "let a = 1").unwrap();
    assert!(run(&d, &["show", "a"]).status.success());
    // the file is replaced by a new network
    std::fs::remove_file(d.join("network.mnet")).unwrap();
    run(&d, &["init"]);
    assert!(!run(&d, &["show", "a"]).status.success());
    run(&d, &["propose", "-e", "let b = 1"]);
    assert_eq!(mathnet::store::Store::open(&d.join("network.mnet")).unwrap().net.defs.len(), 1);
    // killed: commands carry on without it, and a new one can start
    drop(server);
    assert!(run(&d, &["show", "b"]).status.success());
    let mut again = start(&d);
    assert!(run(&d, &["stop"]).status.success());
    assert!(again.0.wait().unwrap().success());
    assert!(text(&run(&d, &["stop"])).contains("no server"));
}

#[test]
fn many_clients_on_open_connections() {
    let d = dir("clients");
    run(&d, &["init"]);
    let _server = start(&d);
    std::thread::scope(|t| {
        for a in 0..8 {
            let d = &d;
            t.spawn(move || {
                let mut s = UnixStream::connect(d.join("network.mnet.sock")).unwrap();
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut ask = |req: serde_json::Value| {
                    writeln!(s, "{req}").unwrap();
                    let mut l = String::new();
                    r.read_line(&mut l).unwrap();
                    serde_json::from_str::<serde_json::Value>(&l).unwrap()
                };
                assert_eq!(ask(serde_json::json!({"nonsense": 1}))["code"], 2);
                for i in 0..25 {
                    let src = format!("input x ~ uniform(0,1)\nlet a{a}.f{i} = x + {i}\ncontract a{a}.f{i}: a{a}.f{i} >= {i}");
                    let v = ask(serde_json::json!({"args": ["prove", "-"], "source": src, "agent": format!("a{a}")}));
                    assert_eq!(v["code"], 0, "{v}");
                }
            });
        }
    });
    let s = mathnet::store::Store::open(&d.join("network.mnet")).unwrap();
    assert_eq!(s.net.defs.len(), 201);
}

#[test]
fn the_guide_is_short_and_its_example_works() {
    let d = dir("guide");
    let start = String::from_utf8(run(&d, &["guide"]).stdout).unwrap();
    assert!(start.len() < 3500, "{} bytes: agents read this every time", start.len());
    // every topic it lists exists
    let topics = start.split("guide TOPIC\n").nth(1).unwrap().lines().map(|l| l.split_whitespace().next().unwrap());
    for t in topics.chain(["stats", "prob."]) {
        assert!(run(&d, &["guide", t]).status.success(), "{t}");
    }
    let example = start.split("<<'EOF'").nth(1).unwrap().split_once('\n').unwrap().1.split("  EOF").next().unwrap();
    run(&d, &["init"]);
    let o = run(&d, &["prove", "-e", example]);
    assert!(o.status.success(), "{}", text(&o));
    assert!(text(&run(&d, &["probe", "P(y > 0) > 0.4 over 1m"])).contains("1000000 runs"));
}

#[test]
fn other_machines_connect_over_tcp() {
    let d = dir("tcp");
    run(&d, &["init"]);
    std::fs::write(d.join("secret.txt"), "input leaked ~ uniform(0, 1)").unwrap();
    let mut c = Command::new(BIN).current_dir(&d).args(["serve", "--listen", "127.0.0.1:0"]).stdout(Stdio::piped()).spawn().unwrap();
    let lines = BufReader::new(c.stdout.take().unwrap()).lines();
    let line = lines.map(|l| l.unwrap()).find(|l| l.starts_with("listening")).unwrap();
    let _server = Server(c);
    let url = line.split_whitespace().nth(2).unwrap().to_string();
    let token = std::fs::read_to_string(d.join("network.mnet.token")).unwrap();
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(std::fs::metadata(d.join("network.mnet.token")).unwrap().permissions().mode() & 0o777, 0o600);

    // a "VM" with only the program, the address and the token
    let vm = dir("tcp-vm");
    let with = |token: Option<&str>, args: &[&str]| {
        let mut c = Command::new(BIN);
        c.current_dir(&vm).args(args).env("MATHNET", &url).env("MATHNET_AGENT", "vm1").env_remove("MATHNET_TOKEN");
        if let Some(t) = token {
            c.env("MATHNET_TOKEN", t);
        }
        c.output().unwrap()
    };
    let go = |args: &[&str]| with(Some(&token), args);
    std::fs::write(vm.join("src.mn"), SRC).unwrap();
    assert!(go(&["prove", "src.mn"]).status.success());
    assert!(text(&go(&["show", "y"])).contains("by vm1"));
    assert!(go(&["render", "y", "-o", "y.svg"]).status.success() && vm.join("y.svg").exists());
    assert!(go(&["guide"]).status.success());

    assert!(text(&with(None, &["list"])).contains("MATHNET_TOKEN"));
    assert!(text(&with(Some("0123456789abcdef"), &["list"])).contains("wrong or missing token"));
    for local_only in [&["stop"][..], &["init"], &["serve"], &["work", "--watch"]] {
        assert_eq!(go(local_only).status.code(), Some(2), "{local_only:?}");
    }
    // talking to it directly: it must not read or write files for anyone
    let raw = |lines: &str| {
        let mut s = std::net::TcpStream::connect(url.strip_prefix("tcp://").unwrap()).unwrap();
        s.write_all(lines.as_bytes()).unwrap();
        let mut l = String::new();
        BufReader::new(s).read_line(&mut l).unwrap();
        l
    };
    let hello = format!("{{\"token\":\"{}\"}}\n", token.trim());
    assert!(raw(&format!("{hello}{{\"args\":[\"prove\",\"secret.txt\"]}}\n")).contains("cannot read your files"));
    raw(&format!("{hello}{{\"args\":[\"render\",\"y\",\"-o\",\"evil.svg\"]}}\n"));
    raw(&format!("{hello}{{\"args\":[\"--net\",\"other.mnet\",\"init\"]}}\n"));
    assert!(!d.join("evil.svg").exists() && !d.join("other.mnet").exists());
    assert!(raw("{\"args\":[\"list\"]}\n").contains("wrong or missing token"));
    assert!(raw(&format!("{}\n", "x".repeat(5000))).len() < 200);
    assert!(run(&d, &["stop"]).status.success());
    assert!(text(&go(&["list"])).contains("cannot reach the server"));
}

#[test]
fn samples_survive_a_restart() {
    let d = dir("disk");
    run(&d, &["init"]);
    let chain: String = (1..3000).map(|i| format!("let f{i} = sin(f{}) + x\n", i - 1)).collect();
    std::fs::write(d.join("chain.mn"), format!("input x ~ normal(0, 1)\nlet f0 = x\n{chain}")).unwrap();
    assert!(run(&d, &["propose", "chain.mn"]).status.success());
    let start = |options: &[&str]| {
        let mut c = Command::new(BIN).current_dir(&d).arg("serve").args(options).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        let mut first = String::new();
        BufReader::new(c.stdout.take().unwrap()).read_line(&mut first).unwrap();
        (Server(c), first)
    };
    let ask = |k: usize| text(&run(&d, &["observe", &format!("f2999 * {k}"), "--runs", "20000"]));
    let cache = d.join("network.mnet.cache");

    let (server, first) = start(&["--cache-disk", "0"]);
    assert!(!first.contains("samples") && !cache.exists());
    let plain = ask(7);
    assert!(run(&d, &["stop"]).status.success());
    drop(server);

    let (server, first) = start(&[]);
    assert!(first.contains(", 0 samples kept"), "{first}");
    (1..=3).for_each(|k| drop(ask(k)));
    assert!(run(&d, &["stop"]).status.success());
    drop(server);
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(std::fs::metadata(&cache).unwrap().permissions().mode() & 0o777, 0o700);

    // still there after a clean stop and after a kill, and the same samples
    for _ in 0..2 {
        let (server, first) = start(&[]);
        assert!(first.contains(" samples kept") && !first.contains(", 0 samples"), "{first}");
        assert_eq!(ask(7), plain);
        drop(server);
    }
    // damage is noticed and computed around
    let seg = cache.join("1.samples");
    let mut bytes = std::fs::read(&seg).unwrap();
    (100..bytes.len()).step_by(1000).for_each(|i| bytes[i] ^= 1);
    std::fs::write(&seg, &bytes).unwrap();
    let (server, _) = start(&[]);
    assert_eq!(ask(7), plain);
    drop(server);
    // made by another build
    let mut key = std::fs::read(cache.join("key")).unwrap();
    key[8] ^= 1;
    std::fs::write(cache.join("key"), key).unwrap();
    let (server, first) = start(&[]);
    assert!(first.contains(", 0 samples kept"), "{first}");
    assert_eq!(ask(7), plain);
    drop(server);
}
