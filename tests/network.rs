use mathnet::eval::{compile, sample, trace};
use mathnet::net::{Bin, Dist, Kind, Net, Op, Status};
use mathnet::parse::{parse, parse_expr};
use mathnet::store::{Mode, Store};
use std::path::PathBuf;

fn path(name: &str) -> PathBuf {
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}.mnet"));
    let _ = std::fs::remove_file(&p);
    p
}
fn store(name: &str) -> Store {
    Store::create(&path(name), 20_000, 1, false).unwrap()
}
fn value(src: &str) -> Vec<f64> {
    let mut n = Net::default();
    let r = parse_expr(&mut n, src).unwrap_or_else(|e| panic!("{src}: {e}"));
    sample(&n, &[r], 1, 0).unwrap().remove(0)
}
fn status(s: &Store, n: &str) -> Status {
    s.net.def(s.id(n).unwrap()).status
}

#[test]
fn a_run_with_given_inputs() {
    let mut s = store("trace");
    s.commit("a", Mode::Propose, "input A[3,3] ~ normal(0, 1)\ninput x ~ uniform(0, 1)\nlet y = A @ transpose(A) * x\nlet z = det(y) > x").unwrap();
    let roots: Vec<_> = ["A", "x", "y", "z"].iter().map(|n| s.net.def(s.id(n).unwrap()).root).collect();
    // the same inputs give the same run
    let all = sample(&s.net, &roots, 1, 7).unwrap();
    let given = std::collections::HashMap::from([(roots[0], all[0].clone()), (roots[1], all[1].clone())]);
    assert_eq!(trace(&s.net, &roots, &given).unwrap(), all);
    let wrong = std::collections::HashMap::from([(roots[0], vec![1.0])]);
    assert!(trace(&s.net, &roots, &wrong).is_err());
}

#[test]
fn arithmetic() {
    for (src, want) in [
        ("1 + 2 * 3", 7.0), ("-2^2", -4.0), ("2^3^2", 512.0), ("2^-1", 0.5), ("10 - 3 - 2", 5.0),
        ("8 / 4 / 2", 1.0), ("--3", 3.0), ("20k + .5", 20000.5), ("1e-3 * 1_000", 1.0), ("min(3, 2) + max([1, 9, 4])", 11.0),
        ("relu(-3) + relu(2)", 2.0), ("select(1 < 2, 10, 20)", 10.0), ("num(true) + sigmoid(0)", 1.5),
    ] {
        assert_eq!(value(src), [want], "{src}");
    }
}

#[test]
fn boolean() {
    for (src, want) in [
        ("true or false and false", 1.0), ("not 1 > 2 and true", 1.0), ("true => false", 0.0),
        ("false => false => false", 1.0), ("true xor true", 0.0), ("all([1, 2] < [2, 2])", 0.0), ("any([1, 2] < [2, 2])", 1.0),
    ] {
        assert_eq!(value(src), [want], "{src}");
    }
}

#[test]
fn bits_of_whole_numbers() {
    let (a, b) = (0xdeadbeefu32, 0x0badf00du32);
    for (src, want) in [
        (format!("{a} xor {b}"), a ^ b), (format!("{a} and {b}"), a & b), (format!("{a} or {b}"), a | b),
        (format!("not {a}"), !a), ("6 or 3 and 5".into(), 6 | 3 & 5), ("not 0 and 255".into(), 255), ("1 + 2 xor 2".into(), 1),
    ] {
        assert_eq!(value(&src), [want as f64], "{src}");
    }
    assert_eq!(value("[1, 2, 4294967295] xor [3, 2, 1]"), [2.0, 0.0, 4294967294.0]);
    assert_eq!(value("[[1, 2], [3, 4]] and 1"), [1.0, 0.0, 1.0, 0.0]);
    assert_eq!(value("9007199254740991 xor 1"), [9007199254740990.0]);
    assert_eq!(value("(5 xor 1) == 4"), [1.0]);
    for src in ["1.5 xor 1", "-1 and 1", "9007199254740992 or 0", "not 4294967296", "not 0.5", "1/0 xor 1", "0 and 1/0"] {
        assert!(value(src)[0].is_nan(), "{src}");
    }
    for src in ["5 xor 1 == 4", "true and 1", "[1, 2] xor [1, 2, 3]", "1 => 1"] {
        assert!(parse_expr(&mut Net::default(), src).is_err(), "{src}");
    }
    // sampled, in every way arguments can come
    let mut n = Net::default();
    let ty = |n: &mut Net, name: &str| n.input(name, Dist::Integer(0.0, 4294967295.0), 8, 1).unwrap();
    let (x, y) = (ty(&mut n, "x"), ty(&mut n, "y"));
    let one = n.constant(1, 1, Kind::Real, vec![1.0]).unwrap();
    let xy = n.node(Op::Bin(Bin::Xor), &[x, y]).unwrap();
    assert_eq!(xy, n.node(Op::Bin(Bin::Xor), &[y, x]).unwrap());
    let x1 = n.node(Op::Bin(Bin::Xor), &[one, x]).unwrap();
    let v = sample(&n, &[x, y, xy, x1], 3000, 5).unwrap();
    for i in 0..v[0].len() {
        assert_eq!((v[2][i] as u64, v[3][i] as u64), (v[0][i] as u64 ^ v[1][i] as u64, v[0][i] as u64 ^ 1));
    }
}

#[test]
fn linear() {
    assert_eq!(value("[[1, 2], [3, 4]] @ [1, 1]"), [3.0, 7.0]);
    assert_eq!(value("transpose([[1, 2, 3], [4, 5, 6]])"), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    assert_eq!(value("det([[0, 2], [3, 4]])"), [-6.0]);
    assert_eq!(value("inv([[0, 2], [4, 0]])"), [0.0, 0.25, 0.5, 0.0]);
    assert_eq!(value("solve([[2, 0], [0, 4]], [2, 2])"), [1.0, 0.5]);
    assert_eq!(value("[[1, 2], [3, 4]][1, 0] + dot([1, 2], [3, 4])"), [14.0]);
    assert_eq!(value("det([[1, 2], [2, 4]])"), [0.0]);
}

#[test]
fn undefined_is_never_true() {
    for src in ["1/0 > 0", "not (1/0 > 0)", "ln(-1) != 1", "exp(1000) > 1", "0/0 == 0/0", "max(1/0, 5) > 1",
                "(1/0)^0 == 1", "all(inv([[1, 2], [2, 4]]) < 1)", "true and 1/0 > 0"] {
        assert!(value(src)[0].is_nan(), "{src}");
    }
    // but a branch that is not taken does no harm
    assert_eq!(value("select(false, ln(-1), 3)"), [3.0]);
    assert_eq!(value("false and 1/0 > 0"), [0.0]);
}

#[test]
fn bad_input_is_an_error() {
    for src in ["let y = y + 1", "let y = z", "let y = 1 +", "let y = 1 < 2 < 3", "let y = 2x", "let y = [1, 2] + [1, 2, 3]",
                "let y = true + 1", "let y = [[1, 2], [3]]", "let y = [1, 2] @ [1, 2]", "let y = 1; let y = 2", "let y = foo(1)",
                "let y = [1, 2][2]", "input x ~ uniform(1, 0)", "let let = 1", "let y = 1 2", "let y = é", "let y = 1e999",
                "input x[0] ~ normal(0, 1)", "let y = 1; contract y: P(y) > 0", "let y = 1; contract y: y"] {
        assert!(parse(&mut Net::default(), src, 1).is_err(), "{src}");
    }
    let deep = format!("let y = {}1{}", "(".repeat(100_000), ")".repeat(100_000));
    assert!(parse(&mut Net::default(), &deep, 1).is_err());
}

#[test]
fn samples_do_not_depend_on_threads_or_neighbours() {
    let mut n = Net::default();
    let s = parse(&mut n, "input A[3,3] ~ normal(0, 1)\nlet d = det(A)", 1).unwrap();
    let d = s.defs[1].root;
    let one = compile(&n, &[d], 5000, 7).run_on(1).unwrap();
    let mut m = Net::default();
    let s = parse(&mut m, "input q ~ normal(0, 1)\nlet z = q*2\ninput A[3,3] ~ normal(0, 1)\nlet d = det(A)", 1).unwrap();
    assert_eq!(one, compile(&m, &[s.defs[3].root], 5000, 7).run_on(8).unwrap());
}

#[test]
fn identical_formulas_share_nodes() {
    let mut n = Net::default();
    parse(&mut n, "input x ~ normal(0,1)\nlet a = sin(x) + 1", 1).unwrap();
    // staged definitions are not visible until applied, so use one batch
    let s = parse(&mut n, "input x ~ normal(0,1)\ninput x ~ normal(0,1)\nlet a = sin(x) + 1\nlet b = 1 + sin(x)", 1).unwrap();
    assert_eq!(s.defs[1].root, s.defs[2].root);
}

#[test]
fn distributions_have_the_right_moments() {
    let mut s = store("moments");
    let src = "
        input n ~ normal(3, 2); let a = n + 0
        contract a: E(a) > 2.9 over 100k; contract a: E(a) < 3.1 over 100k
        contract a: SD(a) > 1.95 over 100k; contract a: SD(a) < 2.05 over 100k
        input i ~ integer(1, 6); let c = i + 0
        contract c: always c >= 1 and c <= 6 and floor(c) == c
        contract c: E(c) > 3.4 over 100k; contract c: E(c) < 3.6 over 100k
        input p ~ bernoulli(0.3); let e = num(p)
        contract e: P(e == 1) < 0.32 over 100k; contract e: P(e == 1) > 0.28 over 100k";
    let o = s.commit("t", Mode::Prove, src).unwrap();
    assert!(o.accepted, "{:#?}", o.verdicts);
}

#[test]
fn prove_mode_is_all_or_nothing() {
    let mut s = store("prove");
    let bad = "input x ~ uniform(0, 1)
        let good = x + 1
        contract good: always good >= 1
        let bad = x - 0.001
        contract bad: always bad > 0 over 100k";
    assert!(!s.commit("t", Mode::Prove, bad).unwrap().accepted);
    assert!(s.net.defs.is_empty());
    assert!(s.commit("t", Mode::Prove, "input x ~ uniform(0,1)\nlet y = x").is_err(), "no contract");
    let few = "input x ~ uniform(0,1)\nlet y = x\ncontract y: y >= 0 over 100";
    assert!(s.commit("t", Mode::Prove, few).unwrap_err().0.contains("at least 20000"));
    let unrelated = "input x ~ uniform(0,1)\nlet y = x + 1\ncontract y: x >= 0";
    assert!(s.commit("t", Mode::Prove, unrelated).unwrap_err().0.contains("does not involve"));
    // An observed 0.9 is not evidence for a true rate of at least 0.9.
    let edge = "input x ~ uniform(0,1)\nlet y = x\ncontract y: P(y < 0.9) >= 0.9";
    assert!(!s.commit("t", Mode::Prove, edge).unwrap().accepted);
}

#[test]
fn proposals_are_tested_then_promoted() {
    let mut s = store("propose");
    s.commit("t", Mode::Propose, "input x ~ uniform(0, 1)
        let base = x * 2
        contract base: always base <= 2
        let top = base + 1
        contract top: always top >= 1
        let wrong = x
        contract wrong: always wrong > 0.5").unwrap();
    let uses = "let z = base\ncontract z: always z >= 0";
    assert!(s.commit("t", Mode::Prove, uses).unwrap_err().0.contains("not verified"));
    assert!(s.promote("t", &["top".into()]).is_err(), "relies on a proposal");
    s.test("t", &[]).unwrap();
    assert_eq!((status(&s, "base"), status(&s, "wrong")), (Status::Passed, Status::Refuted));
    // a new contract makes an earlier pass stale
    s.commit("t", Mode::Propose, "contract top: always top < 2").unwrap();
    assert_eq!(status(&s, "top"), Status::Proposed);
    assert!(!s.promote("t", &["base".into(), "top".into()]).unwrap().accepted);
    assert_eq!(s.promotable(), ["base"]);
    assert!(s.promote("t", &["base".into()]).unwrap().accepted);
    assert!(s.commit("t", Mode::Prove, uses).unwrap().accepted);
    assert!(s.commit("t", Mode::Propose, "contract base: base > 1").is_err(), "verified needs proof");
}

#[test]
fn definitions_never_change_and_survive_reopening() {
    let p = path("reopen");
    let mut s = Store::create(&p, 20_000, 1, false).unwrap();
    let src = "input x ~ uniform(0, 1)\nlet y = x + 1 # note\ncontract y: y >= 1";
    assert!(s.commit("a", Mode::Prove, src).unwrap().accepted);
    let size = std::fs::metadata(&p).unwrap().len();
    assert!(s.commit("b", Mode::Prove, src).unwrap().accepted, "repeating is fine");
    assert_eq!(std::fs::metadata(&p).unwrap().len(), size, "and writes nothing");
    assert!(s.commit("b", Mode::Propose, "let y = x + 2").is_err());
    assert!(s.commit("b", Mode::Propose, "input x ~ uniform(0, 2)").is_err());
    // a crashed writer left half a line
    use std::io::Write;
    std::fs::OpenOptions::new().append(true).open(&p).unwrap().write_all(b"{\"kind\":\"comm").unwrap();
    let mut t = Store::open(&p).unwrap();
    assert_eq!(status(&t, "y"), Status::Verified);
    t.commit("c", Mode::Propose, "let z = y").unwrap();
    s.refresh().unwrap();
    assert_eq!(status(&s, "z"), Status::Proposed);
    assert_eq!(Store::open(&p).unwrap().net.defs.len(), 3);
}

#[test]
fn proven_only_networks_refuse_proposals() {
    let mut s = Store::create(&path("strict"), 20_000, 1, true).unwrap();
    assert!(s.commit("t", Mode::Propose, "let y = 1").is_err());
}

#[test]
fn many_agents_append_at_once() {
    let p = path("agents");
    Store::create(&p, 20_000, 1, false).unwrap();
    let wins: usize = std::thread::scope(|s| {
        let run = |a: usize| {
            let mut st = Store::open(&p).unwrap();
            let mut wins = 0;
            for i in 0..20 {
                let mode = if i % 2 == 0 { Mode::Prove } else { Mode::Propose };
                let src = format!("input x ~ uniform(0, 1)\nlet a{a}.f{i} = x + {a} + {i}\ncontract a{a}.f{i}: a{a}.f{i} >= {}", a + i);
                assert!(st.commit("t", mode, &src).unwrap().accepted);
                // everyone also fights over the same names
                wins += st.commit("t", Mode::Propose, &format!("let shared{i} = {a}")).is_ok() as usize;
            }
            wins
        };
        let hs: Vec<_> = (0..8).map(|a| s.spawn(move || run(a))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).sum()
    });
    assert_eq!(wins, 20, "each shared name has exactly one definition");
    let s = Store::open(&p).unwrap();
    assert_eq!(s.net.defs.len(), 1 + 8 * 20 + 20);
    assert_eq!(s.net.defs.iter().filter(|d| d.status == Status::Verified).count(), 80);
}

fn ask(s: &mut Store, q: &str) -> bool {
    let id = s.dispatch("t", q).unwrap_or_else(|e| panic!("{q}: {e}"));
    s.answer("t", &[id]).unwrap();
    s.probes[id].passed.unwrap()
}

#[test]
fn probes_replace_a_formula_by_name() {
    let mut s = store("probes");
    s.commit("t", Mode::Propose, "input x ~ uniform(0, 1)
        input v[3] ~ normal(0, 1)
        input flag ~ bernoulli(0.5)
        let mid = x * 2
        let twin = x * 2
        let y = mid + 1
        let other = twin + 1
        let m = sum(v) + y
        let pick = select(flag, y, 0)").unwrap();
    for (q, want) in [
        ("always y <= 3", true),
        ("always y == 11 with mid = 10", true),
        ("always y == 2 with x = 0.5", true),
        // x no longer matters once mid is fixed
        ("always y == 11 with mid = 10, x = 0.3", true),
        // `twin` shares mid's node but is a different formula
        ("always other <= 3 and y == 11 with mid = 10", true),
        ("always y > 5 with mid ~ uniform(5, 6)", true),
        ("E(y) > 5 with mid ~ uniform(3, 4)", false),
        ("always y > 2.9 with x = x + 1", true),
        ("always m == 7 with v = 2, mid = 0", true),
        ("always m == 7 with v = [1, 2, 3], mid = 0", true),
        ("always pick == y with flag = true", true),
        ("always x == 4 with x = 4", true),
    ] {
        assert_eq!(ask(&mut s, q), want, "{q}");
    }
    for q in ["always y > 0 with v = 1", "always y > 0 with nope = 1", "always y > 0 with mid = true",
              "always y > 0 with mid = [1, 2]", "always y > 0 with mid = 1, mid = 2", "always 1 < 2",
              "always y > 0 with", "always y > 0 over 10", "always y > 0 with mid ~ bernoulli(0.5)"] {
        assert!(s.dispatch("t", q).is_err(), "{q}");
    }
    assert_eq!(status(&s, "y"), Status::Proposed);
    let n = s.probes.len();
    ask(&mut s, "always y <= 3");
    assert_eq!(s.probes.len(), n, "the same question is one probe");
}

#[test]
fn workers_share_a_queue() {
    let p = path("queue");
    let mut s = Store::create(&p, 20_000, 1, true).unwrap();
    s.commit("t", Mode::Prove, "input x ~ uniform(0, 1)\nlet y = x + 1\ncontract y: y >= 1").unwrap();
    for i in 0..60 {
        s.dispatch("t", &format!("always y < 31.5 with x = {i}")).unwrap();
    }
    std::thread::scope(|t| {
        for w in 0..4 {
            let p = &p;
            t.spawn(move || while !Store::open(p).unwrap().work("w", w).unwrap().is_empty() {});
        }
    });
    let s = Store::open(&p).unwrap();
    assert!(s.probes.iter().enumerate().all(|(i, p)| p.passed == Some(i as f64 + 1.0 < 31.5)));
}

#[test]
fn sweeps_expand_to_probes() {
    use mathnet::parse::expand_sweep;
    let texts = |s: &str| expand_sweep(s).unwrap().into_iter().map(|p| p.probe).collect::<Vec<_>>();
    assert_eq!(texts("always y < 2"), ["always y < 2"]);
    assert_eq!(texts("always y < 2 with x in -0.1..0.1 step 0.1, z = 1 over 20k"),
        ["always y < 2 with x = -0.1, z = 1 over 20k", "always y < 2 with x = 0, z = 1 over 20k", "always y < 2 with x = 0.1, z = 1 over 20k"]);
    let p = expand_sweep("always y < 2 with x in 0..1").unwrap();
    assert_eq!((p.len(), p[3].at[0].1, p[10].at[0].1), (11, 0.3, 1.0));
    assert_eq!(expand_sweep("always y < 2 with x in 0..1, z in 1..3 step 1").unwrap().len(), 33);
    for bad in ["y > 0 with x in 1..0", "y > 0 with x in 0..1 step 0", "y > 0 with x in 0..1 step -1", "y > 0 with x in 0..1 step 1e-9",
                "y > 0 with x in", "y > 0 with x in 0", "y > 0 with x in 0..", "y > 0 with x in 0..1 step"] {
        assert!(expand_sweep(bad).is_err(), "{bad}");
    }
}

#[test]
fn a_bad_point_queues_nothing() {
    let mut s = store("badpoint");
    s.commit("t", Mode::Propose, "input x ~ uniform(0, 1)\nlet y = x + 1").unwrap();
    assert!(s.dispatch_all("t", &["always y > 0", "always nope > 0"]).is_err());
    assert!(s.probes.is_empty());
    assert_eq!(s.dispatch_all("t", &["always y > 0", " always y > 0"]).unwrap(), [0, 0]);
}

#[test]
fn drawings_show_conditions() {
    use mathnet::render::{View, svg};
    let mut s = store("draw");
    s.commit("t", Mode::Prove, "input x ~ uniform(0, 1)\nlet mid = x * 2\ncontract mid: mid >= 0
        let y = mid + 1\ncontract y: y >= 1\nlet apart = x + 5\ncontract apart: apart > 0").unwrap();
    let targets = vec![s.id("y").unwrap(), s.id("apart").unwrap()];
    for ops in [false, true] {
        let mut v = View { targets: targets.clone(), up: 5, down: 0, ops, observe: None, with: String::new(), runs: 1000, seed: 1 };
        let plain = svg(&mut s.net, &v).unwrap();
        assert!(plain.contains("verified</text>") && !plain.contains("altered"));
        v.with = "mid = 10".into();
        let d = svg(&mut s.net, &v).unwrap();
        assert!(d.contains("mean 11 (was ") && d.contains("altered"));
        // `apart` does not use mid, so it keeps its status
        assert_eq!(d.matches("✓ verified").count(), 1);
        v.with = "nope = 1".into();
        assert!(svg(&mut s.net, &v).is_err());
    }
}

#[test]
fn functions_are_written_out_where_called() {
    let mut s = store("functions");
    s.commit("t", Mode::Propose, "
        def sq(x) = x * x   # note
        def rmse(a, b) = sqrt(mean(sq(a - b)))
        def pick(c, m) = select(c, m[1, 0], det(m))
        input x ~ uniform(0, 1)
        let mid = x + 1
        let four = sq(mid) + 0
        let same = mid * mid + 0
        let r = rmse([1, 2, 3], [1, 2, 6])
        let p = pick(x < 2, [[1, 2], [7, 4]])").unwrap();
    let root = |s: &Store, n: &str| s.net.def(s.id(n).unwrap()).root;
    assert_eq!(root(&s, "four"), root(&s, "same"), "a call costs nothing extra");
    assert!(ask(&mut s, "always approx(r, sqrt(3), 1e-12) and p == 7 and x < 1"));
    // conditions reach through calls
    assert!(ask(&mut s, "always four == 9 with mid = 3"));
    assert!(ask(&mut s, "always sq(mid) == 9 with mid = 3"));
    let size = s.net.funcs.len();
    s.commit("t", Mode::Propose, "def sq(x) = x * x").unwrap();
    assert_eq!(s.net.funcs.len(), size);
    for bad in ["def sq(x) = x + x", "def f(x) = x + mid", "def f(x) = f(x)", "def f(x) = g(x)", "def f(x, x) = x", "def f() = 1",
                "def sin(x) = x", "def P(x) = x", "def mid(x) = x", "let sq = 1", "def f(x) = x +", "def f(x) = sq(x, x)", "def f(x) = (x",
                "let z = sq(1, 2)", "let z = sq(true)", "let z = rmse([1, 2], [1, 2, 3])"] {
        assert!(s.commit("t", Mode::Propose, bad).is_err(), "{bad}");
    }
    let e = s.commit("t", Mode::Propose, "let z = sq(true)").unwrap_err().0;
    assert!(e.contains("in `sq`"), "{e}");
    // proven networks take functions too, since they claim nothing
    let mut s = Store::create(&path("strictfn"), 20_000, 1, true).unwrap();
    assert!(s.commit("t", Mode::Prove, "def sq(x) = x * x").unwrap().accepted);
    s.commit("t", Mode::Prove, "input x ~ normal(0, 1)\nlet y = sq(x)\ncontract y: y >= 0").unwrap();
    assert_eq!(status(&s, "y"), Status::Verified);
}

#[test]
fn nested_functions_do_not_explode() {
    let mut src = String::from("def f0(x) = x / 2\n");
    for i in 1..60 {
        src += &format!("def f{i}(x) = f{0}(x) + f{0}(x)\n", i - 1);
    }
    let s = parse(&mut Net::default(), &(src.clone() + "let y = f59(1)"), 1).unwrap();
    assert_eq!(s.defs.len(), 1);
    // different arguments each time really do need 2^n calls
    let mut src = String::from("def g0(x) = x\n");
    for i in 1..60 {
        src += &format!("def g{i}(x) = g{0}(2 * x) + g{0}(2 * x + 1)\n", i - 1);
    }
    let e = parse(&mut Net::default(), &(src + "let y = g59(1)"), 1).unwrap_err().0;
    assert!(e.contains("too many"), "{e}");
}

#[test]
fn loops_are_written_out() {
    for (src, want) in [
        ("repeat(6, r = 1 -> (r + 2 / r) / 2)", 2f64.sqrt()), ("repeat(i in 1..5, f = 1 -> f * i)", 120.0),
        ("repeat(e in [3, 4, 5], s = 0 -> s + e)", 12.0), ("repeat(e in [[1, 2], [3, 4]], s = 0 -> 10 * s + e)", 1234.0),
        // variables step together
        ("repeat(10, a = 0 -> b, b = 1 -> a + b)", 55.0),
        ("repeat(0, x = 7 -> x + 1)", 7.0), ("repeat(i in 3..2, x = 7 -> x + i)", 7.0),
        ("repeat(i in 0..2, s = 0 -> s + repeat(j in 0..i, t = 0 -> t + [1, 10, 100][j]))", 1.0 + 11.0 + 111.0),
        ("repeat(i in 0..1, s = 0 -> s + [5, 6, 7][i + 1] * i)", 7.0), ("repeat(x in [1, 2], x2 = 0 -> x2 + x) + 1", 4.0),
        ("sum(repeat(3, v = [1, 2] -> [[0, 1], [1, 1]] @ v))", 12.0 + 1.0), ("repeat(2 + 1, x = 1 -> 2 * x)", 8.0),
    ] {
        let got = value(src)[0];
        assert!((got - want).abs() < 1e-12, "{src}: {got}");
    }
}

#[test]
fn loops_reject_mistakes() {
    for src in ["repeat(3)", "repeat(3, x = 1)", "repeat(3, x = 1 -> )", "repeat(3, x = 1 -> x", "repeat(3, x = 1 -> x x)", "repeat(0, x = 1 -> nope)",
                "repeat(3, x = 1 -> x, x = 2 -> x)", "repeat(i in 1..3, i = 1 -> i)", "repeat(1.5, x = 1 -> x)", "repeat(-1, x = 1 -> x)",
                "repeat(true, x = 1 -> x)", "repeat(2, x = 1 -> x) + x", "repeat(i in 1..2, x = i -> x)", "repeat(200000, x = 1 -> x)",
                "repeat(1000, x = 1 -> repeat(1000, y = x -> y + 1))", "[1, 2][0 - 1]", "[1, 2][0.5]", "repeat(3, x = 1 -> x])",
                "repeat(4000000000, x = 1 -> x)", "repeat(i in 0..4294967295, x = 1 -> x)"] {
        assert!(parse_expr(&mut Net::default(), src).is_err(), "{src}");
    }
}

#[test]
fn loops_work_with_the_rest() {
    let mut s = store("loops");
    // `r` and `i` are also formulas: loop variables hide them and are no dependency
    let o = s.commit("t", Mode::Prove, "
        def root(a, n) = repeat(n, r = 1 -> (r + a / r) / 2)
        def horner(c, x) = repeat(k in c, s = 0 -> s * x + k)
        input x ~ uniform(1, 4)
        let i = 5
        contract i: i == 5
        let y = root(x, i)
        contract y: always approx(y, sqrt(x), 1e-6)
        let own = repeat(i in 1..3, q = x -> q + i)
        contract own: always approx(own, x + 6, 1e-9)
        let p = horner([1, 0, -1], x)
        contract p: always approx(p, x^2 - 1, 1e-9)").unwrap();
    assert!(o.accepted, "{:#?}", o.verdicts);
    assert!(ask(&mut s, "always approx(y, 1.5, 1e-3) with x = 2.25"));
    // fixing the formula that says how many steps to take
    assert!(!ask(&mut s, "always approx(y, sqrt(x), 1e-6) with i = 2"));
    assert!(s.dispatch("t", "always y > 0 with i ~ uniform(1, 2)").unwrap_err().0.contains("random"));
    assert!(s.dispatch("t", "always own > 0 with i = 2").unwrap_err().0.contains("does not feed"));
    assert!(ask(&mut s, "always repeat(j in 1..3, s = 0 -> s + j) == 6 and y > 0"));
    assert!(s.commit("t", Mode::Propose, "def repeat(x) = x").is_err());
    // a loop in a claim is not a sweep
    use mathnet::parse::expand_sweep;
    assert_eq!(expand_sweep("always repeat(j in 1..3, s = 0 -> s + j) < y with x in 1..2 step 1").unwrap().len(), 2);
}

#[test]
fn search_finds_boundaries_and_optima() {
    use mathnet::search::search;
    let mut s = store("search");
    s.commit("t", Mode::Prove, "input x ~ uniform(0, 1)
        let n = 5
        contract n: n > 0
        let c = 0.2
        contract c: c > 0
        let y = x * n
        contract y: always y >= 0
        let loss = (c - 0.6)^2 + 0.001 * x
        contract loss: always loss < 1
        let bumpy = (c - 0.2) * (c - 0.7)
        contract bumpy: bumpy < 1
        let v = [1, 2]
        contract v: v[0] == 1").unwrap();
    let mut find = |q: &str| {
        let f = search(&mut s, q, None).unwrap_or_else(|e| panic!("{q}: {e}"));
        (f.found.map(|v| v[0].1), f.notes)
    };
    assert_eq!(find("largest n in 1..1000 where always y <= 37").0, Some(37.0));
    assert_eq!(find("smallest n in 1..1000 where P(y > 37) >= 0.5 over 100k").0.map(|n| (74.0..77.0).contains(&n)), Some(true));
    assert_eq!(find("largest n in 0..10 step 0.25 where always y <= 3.6").0, Some(3.5));
    assert_eq!(find("smallest n in 1..9 where always y < 0").0, None);
    assert_eq!(find("c in 0..2 minimizing E(loss)").0, Some(0.6));
    assert_eq!(find("c in 0..2 maximizing E(1 - loss) with x = 0").0, Some(0.6));
    assert!(find("c in 1..2 minimizing E(loss)").1[0].contains("end of the range"));
    let two = find("smallest c in 0..1 where always bumpy < 0");
    assert_eq!(two.0, Some(0.201));
    assert!(two.1[0].contains("more than once"), "{:?}", two.1);
    for bad in ["n in 1..5 where always y > 0", "smallest n in 5..1 where always y > 0", "n in 1..5 minimizing y", "smallest n where y > 0",
                "smallest nope in 1..5 where always y > 0", "smallest c in 0..1 where always y > 0", "smallest v in 0..1 where always v[0] > 0",
                "n in 1..5 minimizing E(y) + 1", "n in 1..5 minimizing E(y", "", "smallest n in 1..5 where", "smallest n in 1..5 where always y > 0 over 5"] {
        assert!(search(&mut s, bad, None).is_err(), "{bad}");
    }
    assert!(s.probes.is_empty());
}

#[test]
fn search_results_become_proven_formulas() {
    use mathnet::search::search;
    let mut s = store("commit_as");
    s.commit("t", Mode::Prove, "input a ~ uniform(1, 100)
        let steps = 20
        contract steps: steps == 20
        let r = repeat(steps, r = a -> repeat(1, steps = r -> (steps + a / steps) / 2))
        contract r: always r > 0
        let twice = 2 * r
        contract twice: always approx(twice, 2 * sqrt(a), 1e-3)
        let k = 3
        contract k: k > 0
        let miss = (k - 7)^2 + a / 100
        contract miss: miss < 40
        let tied = miss + (k - 3)^2
        contract tied: always k < 5 and tied > 0").unwrap();
    let mut go = |q: &str, p: &str| {
        let src = search(&mut s, q, Some(p)).unwrap().source.unwrap();
        let o = s.commit("t", Mode::Prove, &src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        (o.accepted, src)
    };
    let (ok, src) = go("smallest steps in 1..50 where always approx(twice, 2 * sqrt(a), 1e-6)", "fast");
    assert!(ok, "{src}");
    // the loop variables called `r` and `steps` were left alone
    assert!(src.contains("let fast.r = repeat(fast.steps, r = a -> repeat(1, steps = r -> (steps + a / steps) / 2))"), "{src}");
    // the old promise came along
    assert!(src.contains("contract fast.twice: always approx(fast.twice, 2 * sqrt(a), 1e-3)"), "{src}");
    let (ok, src) = go("k in 0..10 minimizing E(miss)", "low");
    assert!(ok && src.contains("let low.k = 7"), "{src}");
    assert!(go("k in 1..10 minimizing SD(miss * k)", "flat").0);
    // better on average, but it would break what `tied` guarantees
    let (ok, src) = go("k in 0..10 minimizing E(tied - 2 * miss)", "broken");
    assert!(!ok, "{src}");
    // already the best: nothing to improve
    assert!(!go("k in 3..4 minimizing E(k)", "same").0);
    assert_eq!(status(&s, "fast.twice"), Status::Verified);
    assert_eq!(s.net.def(s.id("steps").unwrap()).text, "20");
    assert!(search(&mut s, "smallest k in 0..9 where always k > 1 with a = 1", Some("z")).is_err());
}

#[test]
fn search_varies_several_at_once() {
    use mathnet::search::search;
    let mut s = store("search_many");
    s.commit("t", Mode::Prove, "input x ~ uniform(-1, 1)
        let n = 40
        contract n: n > 0
        let a = 0.5
        contract a: a > 0
        let b = 0.5
        contract b: b > 0
        let c = 0.5
        contract c: c > 0
        # a narrow diagonal valley with its lowest point at a = 1.4, b = 0.6
        let valley = 50 * (a + b - 2)^2 + (a - b - 0.8)^2 + 0.01 * x^2
        contract valley: valley >= 0
        # needs a = 1 almost exactly when n is 10
        let work = n * a * (2 - a)
        contract work: work >= 0
        let cubic = b * x + c * x^3
        contract cubic: always abs(cubic) <= 1").unwrap();
    let mut find = |q: &str| search(&mut s, q, None).unwrap_or_else(|e| panic!("{q}: {e}"));
    let near = |f: &mathnet::search::Found, want: &[f64], tol: f64| {
        let got = f.found.as_ref().unwrap();
        assert!(got.iter().zip(want).all(|(g, w)| (g.1 - w).abs() <= tol), "{got:?} {want:?} {}", f.evidence);
    };
    near(&find("a in 0..2, b in 0..2 minimizing E(valley)"), &[1.4, 0.6], 0.05);
    near(&find("a in 0..2, b in 0..2 maximizing P(valley < 0.02)"), &[1.4, 0.6], 0.2);
    near(&find("smallest n in 1..100, a in 0..2 where always work >= 9.99"), &[10.0, 1.0], 0.04);
    let f = find("largest n in 1..100, a in 0..2 where always work <= 50 and a >= 0.4 and a <= 1.5");
    assert!((78.0..=79.0).contains(&f.found.as_ref().unwrap()[0].1), "{:?}", f.found);
    // the best cubic for sin on this range
    let f = find("b in 0.8..1.2, c in -0.3..0 minimizing E((cubic - sin(x))^2)");
    near(&f, &[0.998, -0.1572], 0.003);
    assert!(find("smallest n in 1..9, a in 0..2 where always work >= 9.99").found.is_none());
    for bad in ["a in 0..2, a in 0..1 minimizing E(valley)", "a in 0..2, minimizing E(valley)", "a in 0..2, x2 in 0..1 minimizing E(valley)"] {
        assert!(search(&mut s, bad, None).is_err(), "{bad}");
    }
    let f = search(&mut s, "smallest n in 1..100, a in 0..2 where always work >= 9.9", Some("lean")).unwrap();
    let src = f.source.unwrap();
    assert!(src.contains("let lean.work = lean.n * lean.a * (2 - lean.a)"), "{src}");
    assert!(s.commit("t", Mode::Prove, &src).unwrap().accepted, "{src}");
}
