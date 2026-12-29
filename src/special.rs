//! Special functions and matrix decompositions.
use std::f64::consts::{FRAC_1_SQRT_2, PI};

const NAN: f64 = f64::NAN;
const TINY: f64 = 1e-300;
const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;

pub fn erf(x: f64) -> f64 {
    if x.abs() > 2.5 {
        return x.signum() * (1.0 - erfc_tail(x.abs()));
    }
    // all terms have the same sign, so nothing cancels
    let (mut term, mut sum, mut n) = (x, x, 0.0);
    while term.abs() > 1e-17 * sum.abs() {
        n += 1.0;
        term *= 2.0 * x * x / (2.0 * n + 1.0);
        sum += term;
    }
    TWO_OVER_SQRT_PI * (-x * x).exp() * sum
}

pub fn erfc(x: f64) -> f64 {
    if x > 2.5 { erfc_tail(x) } else { 1.0 - erf(x) }
}

/// Continued fraction for large x, accurate far into the tail.
fn erfc_tail(x: f64) -> f64 {
    let mut f = x;
    for k in (1..=60).rev() {
        f = x + k as f64 / 2.0 / f;
    }
    (-x * x).exp() / (f * PI.sqrt())
}

/// ln |gamma(x)|, Lanczos approximation.
pub fn ln_gamma(x: f64) -> f64 {
    if x <= 0.0 && x.fract() == 0.0 {
        return NAN; // infinite; sin(PI * x) is not exactly 0 there
    }
    if x < 0.5 {
        return (PI / (PI * x).sin().abs()).ln() - ln_gamma(1.0 - x);
    }
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    const C: [f64; 8] = [
        676.5203681218851, -1259.1392167224028, 771.323_428_777_653_1, -176.615_029_162_140_6, 12.507343278686905,
        -0.13857109526572012, 9.984_369_578_019_572e-6, 1.5056327351493116e-7,
    ];
    let x = x - 1.0;
    let sum: f64 = C.iter().enumerate().map(|(i, c)| c / (x + i as f64 + 1.0)).sum();
    let t = x + 7.5;
    0.5 * (2.0 * PI).ln() + (x + 0.5) * t.ln() - t + (0.999_999_999_999_809_9 + sum).ln()
}

/// Inverse of the normal cdf: Acklam's approximation and two Newton steps.
pub fn probit(p: f64) -> f64 {
    if !(p > 0.0 && p < 1.0) {
        return NAN;
    }
    if p > 0.5 {
        return -probit(1.0 - p);
    }
    let horner = |c: &[f64], x: f64| c.iter().fold(0.0, |s, c| s * x + c);
    let mut x = if p < 0.02425 {
        let q = (-2.0 * p.ln()).sqrt();
        horner(&[-7.784894002430293e-3, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783], q)
            / horner(&[7.784695709041462e-3, 0.3224671290700398, 2.445134137142996, 3.754408661907416, 1.0], q)
    } else {
        let q = p - 0.5;
        let r = q * q;
        q * horner(&[-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239], r)
            / horner(&[-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572, 1.0], r)
    };
    for _ in 0..2 {
        let e = 0.5 * erfc(-x * FRAC_1_SQRT_2) - p;
        let step = e * (2.0 * PI).sqrt() * (x * x / 2.0).exp();
        if step.is_finite() {
            x -= step / (1.0 + x * step / 2.0);
        }
    }
    x
}

/// Regularized lower incomplete gamma function P(a, x).
pub fn gamma_inc(a: f64, x: f64) -> f64 {
    if !(a > 0.0 && x >= 0.0) {
        return NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    let scale = (a * x.ln() - x - ln_gamma(a)).exp();
    // both need more terms the larger a is
    let terms = 500 + (20.0 * a.sqrt()).min(1e6) as usize;
    if x < a + 1.0 {
        let (mut term, mut sum, mut n) = (1.0 / a, 1.0 / a, a);
        for _ in 0..terms {
            n += 1.0;
            term *= x / n;
            sum += term;
            if term < sum * 1e-17 {
                return sum * scale;
            }
        }
        NAN
    } else {
        // Lentz's method
        let mut b = x + 1.0 - a;
        let (mut c, mut d) = (1.0 / TINY, 1.0 / b);
        let mut h = d;
        for i in 1..=terms {
            let i = i as f64;
            let an = -i * (i - a);
            b += 2.0;
            d = 1.0 / nonzero(an * d + b);
            c = nonzero(b + an / c);
            h *= d * c;
            if (d * c - 1.0).abs() < 1e-16 {
                return 1.0 - scale * h;
            }
        }
        if (d * c - 1.0).abs() < 1e-12 { 1.0 - scale * h } else { NAN }
    }
}

fn nonzero(x: f64) -> f64 {
    if x.abs() < TINY { TINY } else { x }
}

/// Regularized incomplete beta function I_x(a, b).
pub fn beta_inc(x: f64, a: f64, b: f64) -> f64 {
    if !(a > 0.0 && b > 0.0 && (0.0..=1.0).contains(&x)) {
        return NAN;
    }
    if x == 0.0 || x == 1.0 {
        return x;
    }
    // the fraction converges fast on this side
    if x > (a + 1.0) / (a + b + 2.0) {
        return 1.0 - beta_inc_near(1.0 - x, b, a);
    }
    beta_inc_near(x, a, b)
}

fn beta_inc_near(x: f64, a: f64, b: f64) -> f64 {
    let scale = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (-x).ln_1p()).exp() / a;
    let (mut c, mut d) = (1.0, 1.0 / nonzero(1.0 - (a + b) * x / (a + 1.0)));
    let mut h = d;
    let mut change = 1.0;
    for m in 1..=500 + (20.0 * a.max(b).sqrt()).min(1e6) as usize {
        let m = m as f64;
        for t in [
            m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0)),
        ] {
            d = 1.0 / nonzero(1.0 + t * d);
            c = nonzero(1.0 + t / c);
            change = d * c;
            h *= change;
        }
        if (change - 1.0).abs() < 1e-16 {
            break;
        }
    }
    if (change - 1.0).abs() < 1e-12 { scale * h } else { NAN }
}

fn is_symmetric(a: &[f64], n: usize) -> bool {
    let size = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    // NaN fails the comparison
    (0..n).all(|i| (0..=i).all(|j| (a[i * n + j] - a[j * n + i]).abs() <= 1e-9 * size))
}

/// Lower triangle L with L @ L' = a; undefined unless a is symmetric and positive definite.
pub fn cholesky(a: &[f64], n: usize, l: &mut [f64]) {
    l.fill(0.0);
    let mut ok = is_symmetric(a, n);
    for i in 0..n {
        for j in 0..=i {
            let s = a[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            if i == j {
                ok &= s > 0.0;
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    if !ok || l.iter().any(|x| !x.is_finite()) {
        l.fill(NAN);
    }
}

/// Eigenvalues (largest first) and matching unit eigenvectors (as columns) of a
/// symmetric matrix, by Jacobi rotations. `None` if it is not symmetric.
pub fn eigen(a: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    if !is_symmetric(a, n) {
        return None;
    }
    let mut a = a.to_vec();
    let mut v = vec![0.0; n * n];
    (0..n).for_each(|i| v[i * n + i] = 1.0);
    let total: f64 = a.iter().map(|x| x * x).sum();
    for _ in 0..100 {
        let off: f64 = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j].powi(2)).sum();
        if off <= total * 1e-32 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p * n + q] == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * a[p * n + q]);
                let t = if theta >= 0.0 { 1.0 } else { -1.0 } / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for k in 0..n {
                    let (x, y) = (a[k * n + p], a[k * n + q]);
                    (a[k * n + p], a[k * n + q]) = (c * x - s * y, s * x + c * y);
                }
                for k in 0..n {
                    let (x, y) = (a[p * n + k], a[q * n + k]);
                    (a[p * n + k], a[q * n + k]) = (c * x - s * y, s * x + c * y);
                    let (x, y) = (v[k * n + p], v[k * n + q]);
                    (v[k * n + p], v[k * n + q]) = (c * x - s * y, s * x + c * y);
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let mut vecs = vec![0.0; n * n];
    for (to, &from) in order.iter().enumerate() {
        // An eigenvector's sign is arbitrary: make its largest entry positive.
        let big = (0..n).map(|k| v[k * n + from]).fold(0.0f64, |m, x| if x.abs() > m.abs() + 1e-12 { x } else { m });
        (0..n).for_each(|k| vecs[k * n + to] = v[k * n + from] * big.signum());
    }
    Some((order.iter().map(|&i| a[i * n + i]).collect(), vecs))
}
