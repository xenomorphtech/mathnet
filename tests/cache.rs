//! In a file of its own because the cache belongs to the whole process.
use mathnet::cache;
use mathnet::eval::{compile, mix, sample};
use mathnet::net::Net;
use mathnet::parse::parse;

/// Formulas over scalars, vectors and matrices, with overflows and undefined
/// values in between.
fn random_net(seed: u64, n: usize) -> String {
    let mut z = seed;
    let mut next = |n: usize| {
        z = mix(z);
        z as usize % n
    };
    let mut s = String::from("input x ~ normal(0, 1)\ninput v[3] ~ uniform(-2, 2)\ninput m[3,3] ~ normal(0, 1)\ninput b ~ bernoulli(0.3)\n");
    let (mut sc, mut ve) = (vec!["x".to_string()], vec!["v".to_string()]);
    for i in 0..n {
        let (a, b) = (sc[next(sc.len())].clone(), sc[sc.len() - 1 - next(sc.len().min(4))].clone());
        let (p, q) = (ve[next(ve.len())].clone(), ve[ve.len() - 1 - next(ve.len().min(3))].clone());
        let scalar = [
            format!("{a} * {b} + 1"), format!("{a} - {b} / 3"), format!("1 / ({a} * {b})"), format!("exp({a} * 9) * {b}"),
            format!("sum({p}) * {a}"), format!("select(b, {a}, {b})"), format!("ln({a}) + {b}"), format!("{p}[1] - norm({q})"),
            format!("max({a}, {b}) ^ 3"), format!("tanh({a} * 1e200 * {b})"), format!("det(m) * {a}"), format!("sin({a}) / {b}"),
            format!("mean([{a}, {b}, 2])"), format!("prod({p} * {a})"),
        ];
        let vector = [
            format!("m @ {p}"), format!("{p} * {a} - {q}"), format!("sort({p}) + {q}"), format!("cumsum({p}) * 1e150"),
            format!("solve(m, {p})"), format!("[{a}, {b}, 0.5]"), format!("transpose(m) @ ({p} / {q})"),
        ];
        if next(3) > 0 {
            s += &format!("let s{i} = {}\n", scalar[next(scalar.len())]);
            sc.push(format!("s{i}"));
        } else {
            s += &format!("let v{i} = {}\n", vector[next(vector.len())]);
            ve.push(format!("v{i}"));
        }
    }
    s
}

fn bits(v: &[Vec<f64>]) -> Vec<Vec<u64>> {
    // NaN has many forms that all mean "undefined"
    v.iter().map(|v| v.iter().map(|x| if x.is_nan() { 0x7ff8 << 48 } else { x.to_bits() }).collect()).collect()
}

#[test]
fn cached_samples_are_the_same_samples() {
    let (mut finite, mut undefined, mut saved) = (0, 0, 0);
    for seed in 0..60 {
        // small enough that it also has to throw things away
        cache::set_limit(if seed % 2 == 0 { 64 << 20 } else { 1 << 20 });
        let src = random_net(seed, 60);
        let mut net = Net::default();
        let roots: Vec<u32> = parse(&mut net, &src, 1).unwrap().defs.iter().map(|d| d.root).collect();
        for step in 0..30u64 {
            let pick = |k: u64| roots[mix(seed * 1000 + step * 10 + k) as usize % roots.len()];
            let (roots, runs) = ([pick(0), pick(1), pick(2)], [700, 1500, 3000][step as usize % 3]);
            let plain = sample(&net, &roots, runs, step % 2).unwrap();
            let p = compile(&net, &roots, runs, step % 2);
            saved += net.cone(&roots).len() - p.len();
            assert_eq!(bits(&p.run_on(1 + step as usize % 3).unwrap()), bits(&plain), "seed {seed} step {step}");
            finite += plain.iter().flatten().filter(|x| x.is_finite()).count();
            undefined += plain.iter().flatten().filter(|x| x.is_nan()).count();
            assert!(plain.iter().flatten().all(|x| !x.is_infinite()), "seed {seed}");
        }
        let (_, bytes) = cache::lock().as_ref().unwrap().usage();
        assert!(bytes <= 64 << 20 && (seed % 2 == 0 || bytes <= 1 << 20));
    }
    assert!(finite > 100_000 && undefined > 100_000 && saved > 10_000, "{finite} {undefined} {saved}");

    // A change at the top leaves everything below it known, also in another
    // network and under other names.
    cache::set_limit(64 << 20);
    let chain = |name: &str| {
        let body = (1..5000).map(|i| format!("let {name}{i} = sin({name}{}) + x\n", i - 1));
        format!("input x ~ normal(0, 1)\nlet {name}0 = x\n{}", body.collect::<String>())
    };
    let mut steps = vec![];
    for (name, top) in [("f", "f4999 * 2"), ("f", "f4999 * 3"), ("other", "other4999 * 4")] {
        let mut net = Net::default();
        let src = chain(name) + "let top = " + top;
        let root = parse(&mut net, &src, 1).unwrap().defs.last().unwrap().root;
        let p = compile(&net, &[root], 2000, 5);
        steps.push(p.len());
        assert_eq!(bits(&p.run().unwrap()), bits(&sample(&net, &[root], 2000, 5).unwrap()));
    }
    assert!(steps[0] > 9000 && steps[1] > 9000 && steps[2] == 3, "{steps:?}");

    // same formula, other distribution or input name: not the same thing
    let content = |src: &str| {
        let mut net = Net::default();
        let root = parse(&mut net, src, 1).unwrap().defs[1].root;
        net.content(root)
    };
    let a = content("input x ~ uniform(0, 1)\nlet y = x + 1");
    assert_eq!(a, content("input x ~ uniform(0, 1)\nlet renamed = x + 1"));
    for other in ["input x ~ uniform(0, 2)\nlet y = x + 1", "input z ~ uniform(0, 1)\nlet y = z + 1", "input x ~ uniform(0, 1)\nlet y = x + 2",
        "input x ~ uniform(0, 1)\nlet y = x - 1", "input x[2] ~ uniform(0, 1)\nlet y = x + 1"] {
        assert_ne!(a, content(other), "{other}");
    }
    cache::set_limit(0);
}
