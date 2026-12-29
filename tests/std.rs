//! The standard library against values from SciPy (see make_std_values.py).
use mathnet::eval::sample;
use mathnet::net::Status;
use mathnet::parse::{parse, parse_expr};
use mathnet::store::{Mode, Store};
use std::collections::HashSet;
use std::path::PathBuf;

fn store(name: &str) -> Store {
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("std-{name}.mnet"));
    let _ = std::fs::remove_file(&p);
    let mut s = Store::create(&p, 20_000, 1, false).unwrap();
    s.add_std("std").unwrap();
    s
}

const VALUES: &str = include_str!("std_values.txt");

#[test]
fn agrees_with_scipy() {
    let mut s = store("values");
    let mut wrong = vec![];
    for line in VALUES.lines() {
        let [tol, expr, want] = line.split(" | ").collect::<Vec<_>>().try_into().unwrap();
        let tol: f64 = tol.parse().unwrap();
        let want: Vec<f64> = want.split(' ').map(|x| x.parse().unwrap()).collect();
        let got = parse_expr(&mut s.net, expr).and_then(|n| sample(&s.net, &[n], 1, 0));
        let ok = got.as_ref().is_ok_and(|g| {
            g[0].len() == want.len() && g[0].iter().zip(&want).all(|(g, w)| (g - w).abs() <= tol * w.abs().max(1.0))
        });
        if !ok {
            wrong.push(format!("{expr}\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn every_function_is_checked() {
    let s = store("coverage");
    let calls = |text: &str| -> HashSet<String> {
        let word = |c: char| !(c.is_alphanumeric() || c == '_' || c == '.');
        text.split(word).filter(|w| s.net.funcs.contains_key(*w)).map(String::from).collect()
    };
    // directly, or as part of one that is
    let mut seen = calls(VALUES);
    let mut todo: Vec<String> = seen.iter().cloned().collect();
    while let Some(f) = todo.pop() {
        todo.extend(calls(&s.net.funcs[&f].body).into_iter().filter(|c| seen.insert(c.clone())));
    }
    let missing: Vec<&String> = s.net.funcs.keys().filter(|f| !seen.contains(*f)).collect();
    assert!(missing.is_empty(), "{missing:?}");
    assert_eq!(s.net.funcs.len(), mathnet::STD.lines().filter(|l| l.starts_with("def ")).count());
}

#[test]
fn functions_take_functions() {
    let mut s = store("higher");
    let o = s.commit("t", Mode::Prove, "
        input x ~ uniform(1, 2)
        let k = 3
        contract k: k == 3
        def apply(f, x) = f(x)
        def twice(f, x) = apply(f, apply(f, x))
        def add(a, b) = a + b
        def fold(f, v, start) = repeat(e in v, s = start -> f(s, e))
        let a = twice(t -> t * k, x)
        contract a: always approx(a, 9 * x, 1e-9)
        let b = fold(add, [1, 2, 3], 0) + fold((s, e) -> s * e, [2, 3], 1) + fold(max, [4, 9, 2], 0)
        contract b: b == 21
        # the inner x and t are the lambda's own; the outer t is captured
        let c = twice(t -> apply(x -> x + t, 1), x)
        contract c: always approx(c, x + 2, 1e-9)").unwrap();
    assert!(o.accepted, "{:#?}", o.verdicts);
    // conditions reach what a lambda captured
    let id = s.dispatch("t", "always approx(a, 4 * x, 1e-9) with k = 2").unwrap();
    s.answer("t", &[id]).unwrap();
    assert_eq!(s.probes[id].passed, Some(true), "{:?}", s.probes[id]);
    for bad in ["twice(3, x)", "twice(add, x)", "twice(nope, x)", "apply(t -> y, x)", "sin(cos)", "apply(t -> t, t)", "apply(t ->, x)",
                "apply(t -> t t, x)", "add(sin, 1)", "fold((s, s) -> s, [1], 0)", "twice + 1", "range(x)", "zeros(2, 0 - 1)", "row([1, 2], 2)",
                "slice([1, 2], 1, 0)", "stack([1, 2], [[1, 2]])", "sort([[1, 2]])"] {
        assert!(parse_expr(&mut s.net, bad).is_err(), "{bad}");
    }
    assert!(s.commit("t", Mode::Propose, "let pi = 3").is_err());
    assert!(s.commit("t", Mode::Propose, "def pow(f) = f(f)\nlet z = pow(pow)").is_err(), "no endless recursion");
}

#[test]
fn undefined_where_mathematics_says_so() {
    let mut s = store("undefined");
    for e in ["eigvals([[1, 2], [3, 4]])[0]", "cholesky([[1, 2], [2, 1]])[0]", "probit(0)", "probit(1.5)", "lgamma(0)", "lgamma(-2)", "gammainc(-1, 1)",
              "betainc(2, 1, 1)", "mod(1, 0)", "asin(2)", "argmax([1, 1/0])", "sort([1, 0/0])[0]", "stats.correlation([1, 1], [1, 2])"] {
        let n = parse_expr(&mut s.net, e).unwrap_or_else(|x| panic!("{e}: {x}"));
        assert!(sample(&s.net, &[n], 1, 0).unwrap()[0][0].is_nan(), "{e}");
    }
}

#[test]
fn quantile_functions_give_their_distribution() {
    let mut s = store("quantiles");
    let o = s.commit("t", Mode::Prove, "
        input u ~ uniform(0, 1)
        let e = prob.exponential_quantile(u, 4)
        contract e: E(e) > 0.245 over 100k
        contract e: E(e) < 0.255 over 100k
        let n = prob.normal_quantile(u, 10, 2)
        contract n: SD(n) > 1.97 over 100k
        contract n: SD(n) < 2.03 over 100k").unwrap();
    assert!(o.accepted, "{:#?}", o.verdicts);
    assert_eq!(s.net.def(s.id("e").unwrap()).status, Status::Verified);
}

#[test]
fn networks_keep_their_own_definitions() {
    let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("std-old.mnet");
    let _ = std::fs::remove_file(&p);
    let mut s = Store::create(&p, 20_000, 1, true).unwrap();
    s.commit("t", Mode::Prove, "def num.cube(x) = x^3").unwrap();
    let added = s.add_std("std").unwrap().len();
    assert_eq!(added + 1, s.net.funcs.len());
    assert_eq!(s.net.funcs["num.cube"].body, "x^3");
    assert!(s.add_std("std").unwrap().is_empty());
    let size = parse(&mut s.net, "let y = num.cube(2)", 1).unwrap().defs.len();
    assert_eq!(size, 1);
}
