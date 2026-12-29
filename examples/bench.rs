//! cargo run --release --example bench : where sampling time goes.
use mathnet::eval::compile;
use mathnet::net::Net;
use mathnet::parse::parse;
use std::time::Instant;

fn main() {
    let deep: String = {
        // pseudo-random network of 20,000 formulas
        let (mut s, mut z) = (String::from("input x ~ normal(0,1)\nlet f0 = x\n"), 1u64);
        let mut next = |n: u64| {
            z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (z >> 33) % n
        };
        for i in 1..20000u64 {
            let (a, b) = (i - 1 - next(i.min(200)), next(i));
            s += &match next(3) {
                0 => format!("let f{i} = tanh(f{a}) + 0.5*f{b}\n"),
                1 => format!("let f{i} = sin(f{a}) * tanh(f{b})\n"),
                _ => format!("let f{i} = max(f{a}, f{b} - 1)\n"),
            };
        }
        s + "let out = f19999"
    };
    let poly = String::from("input x ~ uniform(-1,1)\nlet out = repeat(i in 1..200, s = 0 -> s * x + i / 100 - s / 7)");
    let gd = String::from(
        "input X[16,2] ~ normal(0, 1)\ninput noise[16] ~ normal(0, 0.05)\nlet y = X @ [2, -1] + noise
         let out = norm(repeat(60, w = [0, 0] -> w - 0.3 * transpose(X) @ (X @ w - y) / 16) - [2, -1])",
    );
    let small = String::from("input a ~ uniform(0,1)\ninput b ~ normal(0,1)\nlet out = exp(-a) * b + sqrt(a) > 0.2");
    for (name, src, runs) in [("deep", &deep, 20_000), ("poly", &poly, 1_000_000), ("descent", &gd, 100_000), ("small", &small, 1_000_000)] {
        let mut net = Net::default();
        let s = parse(&mut net, src, 1).unwrap();
        let root = s.defs.last().unwrap().root;
        let t = Instant::now();
        let p = compile(&net, &[root], runs, 1);
        let c = t.elapsed();
        let mut best = [f64::MAX; 2];
        for (i, threads) in [1, 12].into_iter().enumerate() {
            for _ in 0..3 {
                let t = Instant::now();
                std::hint::black_box(p.run_on(threads).unwrap());
                best[i] = best[i].min(t.elapsed().as_secs_f64());
            }
        }
        let v = p.run_on(12).unwrap().remove(0);
        let known: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
        print!("mean {:<22} of {:7}  ", known.iter().sum::<f64>() / known.len() as f64, known.len());
        let n = net.cone(&[root]).len();
        println!(
            "{name:8} {n:6} nodes {runs:8} runs  compile {:6.2} ms  1 thread {:7.1} ms ({:5.2} ns/node/run)  12 threads {:6.1} ms",
            c.as_secs_f64() * 1e3, best[0] * 1e3, best[0] * 1e9 / (n * runs) as f64, best[1] * 1e3
        );
    }
}
