//! exp, ln, sin, cos, tanh without branches or table lookups, so that the
//! compiler can work on several values at once. Methods and constants are those
//! of fdlibm; errors stay within about 2 units in the last place.
//!
//! Only +, -, *, / and bit operations are used, so every CPU gets the same bits.

/// Adding this rounds to a whole number and leaves it in the low bits.
const ROUND: f64 = 6755399441055744.0; // 1.5 * 2^52
const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;

/// 2^k for a whole k in -1022..=1023
#[inline(always)]
fn pow2(k: f64) -> f64 {
    f64::from_bits((k + ROUND).to_bits().wrapping_add(1023) << 52)
}

/// x = k ln2 + r with |r| < 0.35; returns k and e^r - 1
#[inline(always)]
fn exp_parts(x: f64) -> (f64, f64) {
    let k = (x * std::f64::consts::LOG2_E + ROUND) - ROUND;
    let hi = x - k * LN2_HI;
    let lo = k * LN2_LO;
    let r = hi - lo;
    let t = r * r;
    let c = r
        - t * (1.66666666666666019037e-01
            + t * (-2.77777777770155933842e-03
                + t * (6.61375632143793436117e-05
                    + t * (-1.65339022054652515390e-06 + t * 4.13813679705723846039e-08))));
    (k, hi - (lo - r * c / (2.0 - c)))
}

#[inline(always)]
pub fn exp(x: f64) -> f64 {
    let x = if x > 710.0 { 710.0 } else if x < -746.0 { -746.0 } else { x };
    let (k, m) = exp_parts(x);
    // in two factors, since 2^k itself may be out of range
    let half = (k * 0.5 + ROUND) - ROUND;
    (1.0 + m) * pow2(half) * pow2(k - half)
}

#[inline(always)]
pub fn tanh(x: f64) -> f64 {
    let a = x.abs();
    let a = if a > 22.0 { 22.0 } else { a };
    let (k, m) = exp_parts(-2.0 * a);
    let p = pow2(k);
    let e = p * m + (p - 1.0);
    (-e / (2.0 + e)).copysign(x)
}

/// Undefined (NaN) for x <= 0.
#[inline(always)]
pub fn ln(x: f64) -> f64 {
    let tiny = x < f64::MIN_POSITIVE;
    let y = if tiny { x * 18014398509481984.0 } else { x }; // 2^54
    const SQRT_HALF: u64 = 0x3fe6a09e << 32;
    let t = y.to_bits().wrapping_add((0x3ff0 << 48) - SQRT_HALF);
    // the exponent, turned into a float by placing it in the low bits of 2^52
    let k = f64::from_bits((t >> 52) | 0x4330 << 48) - 4503599627370496.0 - 1023.0;
    let k = if tiny { k - 54.0 } else { k };
    let f = f64::from_bits((t & 0xfffffffffffff).wrapping_add(SQRT_HALF)) - 1.0;
    let hfsq = 0.5 * f * f;
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * (3.999999999940941908e-01 + w * (2.222219843214978396e-01 + w * 1.531383769920937332e-01));
    let t2 = z
        * (6.666666666666735130e-01
            + w * (2.857142874366239149e-01 + w * (1.818357216161805012e-01 + w * 1.479819860511658591e-01)));
    let r = s * (hfsq + (t1 + t2)) + k * LN2_LO - hfsq + f + k * LN2_HI;
    if x > 0.0 { r } else { f64::NAN }
}

/// `sin` and `cos` are only accurate up to here.
pub const TRIG_MAX: f64 = 1e6;

#[inline(always)]
fn sin_cos(x: f64, turn: u64) -> f64 {
    let shifted = x * std::f64::consts::FRAC_2_PI + ROUND;
    let q = shifted.to_bits().wrapping_add(turn);
    let k = shifted - ROUND;
    // x - k pi/2, with pi/2 in three parts; the result is y0 + y1
    let t = x - k * 1.57079632673412561417e+00;
    let w = k * 6.07710050630396597660e-11;
    let r = t - w;
    let w = k * 2.02226624879595063154e-21 - ((t - r) - w);
    let y0 = r - w;
    let y1 = (r - y0) - w;

    let z = y0 * y0;
    let v = z * y0;
    let p = 8.33333333332248946124e-03
        + z * (-1.98412698298579493134e-04
            + z * (2.75573137070700676789e-06
                + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)));
    let sin = y0 - ((z * (0.5 * y1 - v * p) - y1) - v * -1.66666666666666324348e-01);
    let p = z
        * (4.16666666666666019037e-02
            + z * (-1.38888888888741095749e-03
                + z * (2.48015872894767294178e-05
                    + z * (-2.75573143513906633035e-07
                        + z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))));
    let hz = 0.5 * z;
    let w = 1.0 - hz;
    let cos = w + (((1.0 - w) - hz) + (z * p - y0 * y1));

    let v = if q & 1 == 0 { sin } else { cos };
    f64::from_bits(v.to_bits() ^ ((q & 2) << 62))
}

#[inline(always)]
pub fn sin(x: f64) -> f64 {
    sin_cos(x, 0)
}

#[inline(always)]
pub fn cos(x: f64) -> f64 {
    sin_cos(x, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Together with the comparison below, this shows they are right everywhere.
    #[test]
    fn the_same_bits_on_every_system() {
        let all: [(fn(f64) -> f64, u64); 5] = [
            (exp, 0x229c404db1926146), (ln, 0xa402b407696723c0), (sin, 0xbac9f127cb5d7d05),
            (cos, 0xa83d78759801b642), (tanh, 0x13f10f9b417489c0),
        ];
        for (i, (f, want)) in all.into_iter().enumerate() {
            let hash = (0..2_000_000).fold(0u64, |h, k| {
                let y = f((k as f64 - 1e6) * 7.0e-4 + 0.00031);
                (h ^ if y.is_nan() { 1 } else { y.to_bits() }).wrapping_mul(0x100000001b3).rotate_left(23)
            });
            assert_eq!(hash, want, "function {i}");
        }
    }

    /// distance in units in the last place
    #[cfg(not(windows))]
    fn ulps(a: f64, b: f64) -> f64 {
        if a == b || (a.is_nan() && b.is_nan()) {
            return 0.0;
        }
        (a - b).abs() / (f64::from_bits(b.abs().to_bits() + 1) - b.abs())
    }

    #[cfg(not(windows))]
    fn worst(name: &str, f: fn(f64) -> f64, g: fn(f64) -> f64, xs: impl Iterator<Item = f64>, max: f64) {
        let (mut most, mut at) = (0.0, 0.0);
        for x in xs {
            let u = ulps(f(x), g(x));
            assert!(!u.is_nan(), "{name}({x}) = {} instead of {}", f(x), g(x));
            if u > most {
                (most, at) = (u, x);
            }
        }
        println!("{name}: at most {most:.2} ulp off, at {at}");
        assert!(most <= max, "{name}({at}) = {} instead of {}", f(at), g(at));
    }

    /// Not on Windows, whose own functions are less exact.
    #[cfg(not(windows))]
    #[test]
    fn close_to_the_standard_library() {
        let line = |lo: f64, hi: f64| (0..400_001).map(move |i| lo + (hi - lo) * i as f64 / 400_000.0);
        // every scale, both signs
        let scales = |max: i32| (-300 * 40..max * 40).flat_map(|i| {
            let x = 10f64.powf(i as f64 / 40.0);
            [x, -x]
        });
        let odd = [0.0, -0.0, f64::NAN, f64::MIN_POSITIVE, 5e-324, 1.0, -1.0];
        let near_pi = (0..600_000).map(|k| k as f64 * std::f64::consts::FRAC_PI_2);
        worst("exp", exp, f64::exp, line(-745.0, 709.7).chain(line(-1.0, 1.0)).chain(scales(2)).chain(odd), 1.5);
        worst("tanh", tanh, f64::tanh, line(-25.0, 25.0).chain(line(-1.0, 1.0)).chain(scales(300)).chain(odd), 3.0);
        let good = |x: &f64| *x > 0.0;
        worst("ln", ln, f64::ln, line(1e-9, 3.0).chain(scales(300)).chain(odd).filter(good), 1.5);
        assert!(ln(0.0).is_nan() && ln(-1.0).is_nan() && ln(f64::NAN).is_nan());
        assert!(exp(711.0).is_infinite() && exp(-800.0) == 0.0);
        let trig = || line(-20.0, 20.0).chain(line(-1e6, 1e6)).chain(scales(6)).chain(odd).chain(near_pi.clone());
        worst("sin", sin, f64::sin, trig(), 1.5);
        worst("cos", cos, f64::cos, trig(), 1.5);
        assert!(sin(-0.0).is_sign_negative() && tanh(-0.0).is_sign_negative());
    }
}
