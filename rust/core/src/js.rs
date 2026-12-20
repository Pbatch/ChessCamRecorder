//! JavaScript's maths, where Rust's differs, so results match what the TypeScript computed in V8.
//!
//! The transcendental
//! functions come from the libm crate (FreeBSD msun, i.e. fdlibm, as V8 uses) on every platform, rather than from
//! whatever C library a native build links.
#![expect(clippy::float_cmp, reason = "JavaScript compares numbers exactly")]

/// Math.max(a, b): NaN if either is NaN (`f64::max` would return the other)
#[inline]
#[must_use]
pub fn max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b || (a == b && b.to_bits() == (-0.0f64).to_bits()) {
        a
    } else {
        b
    }
}

/// Math.min(a, b)
#[inline]
#[must_use]
pub fn min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b || (a == b && a.to_bits() == (-0.0f64).to_bits()) {
        a
    } else {
        b
    }
}

/// Math.exp
#[inline]
#[must_use]
pub fn exp(x: f64) -> f64 {
    libm::exp(x)
}

/// Math.log
#[inline]
#[must_use]
pub fn ln(x: f64) -> f64 {
    libm::log(x)
}

/// Math.tanh
#[inline]
#[must_use]
pub fn tanh(x: f64) -> f64 {
    libm::tanh(x)
}

/// Math.pow (and `**`)
#[inline]
#[must_use]
pub fn pow(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

/// Math.atan2
#[inline]
#[must_use]
pub fn atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

/// Math.round: halves round up, towards +Infinity
#[inline]
#[must_use]
pub fn round(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let floor = x.floor();
    if x - floor >= 0.5 { floor + 1.0 } else { floor }
}

/// Math.sign
#[inline]
#[must_use]
pub fn sign(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        x
    } else if x > 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// `x || fallback` for a number: the fallback for 0 and NaN
#[inline]
#[must_use]
pub fn or(x: f64, fallback: f64) -> f64 {
    if x == 0.0 || x.is_nan() { fallback } else { x }
}

/// Math.hypot(x, y) as V8 computes it: normalised by the larger, with Kahan summation
#[must_use]
pub fn hypot(x: f64, y: f64) -> f64 {
    let values = [x, y];
    let mut abs = [0.0f64; 2];
    let mut nan = false;
    let mut top = 0.0f64;
    for (i, &value) in values.iter().enumerate() {
        if value.is_nan() {
            nan = true;
        } else {
            abs[i] = value.abs();
            if abs[i] > top {
                top = abs[i];
            }
        }
    }
    if top == f64::INFINITY {
        return f64::INFINITY;
    }
    if nan {
        return f64::NAN;
    }
    if top == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut compensation = 0.0f64;
    for value in abs {
        let n = value / top;
        let summand = n * n - compensation;
        let preliminary = sum + summand;
        compensation = (preliminary - sum) - summand;
        sum = preliminary;
    }
    sum.sqrt() * top
}

/// A whole number as JavaScript writes it, e.g. in a FEN or move numbers
#[must_use]
#[expect(clippy::cast_possible_truncation, reason = "a whole number below 1e21 fits in an i128")]
pub fn int_string(x: f64) -> String {
    if x == 0.0 {
        "0".to_string()
    } else if x.abs() < 1e21 && x == x.trunc() {
        format!("{}", x as i128)
    } else {
        format!("{x}")
    }
}

/// Number(text) for the move counters of a FEN, which must then be whole: NaN for what JavaScript can't read
#[must_use]
pub fn number(text: &str) -> f64 {
    let t = text.trim();
    match t {
        "" => return 0.0,
        "Infinity" | "+Infinity" => return f64::INFINITY,
        "-Infinity" => return f64::NEG_INFINITY,
        _ => {}
    }
    // Rust also reads "inf" and "nan", which JavaScript doesn't; JavaScript reads hex, which no FEN has
    if t.chars().any(|c| c.is_alphabetic() && c != 'e' && c != 'E') {
        return f64::NAN;
    }
    t.parse::<f64>().unwrap_or(f64::NAN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_halves_up() {
        assert_eq!(round(2.5), 3.0);
        assert_eq!(round(-2.5), -2.0);
        assert_eq!(round(0.499_999_999_999_999_94), 0.0);
    }

    #[test]
    fn hypot_matches_simple_cases() {
        assert_eq!(hypot(3.0, 4.0), 5.0);
        assert_eq!(hypot(0.0, 0.0), 0.0);
        assert!(hypot(f64::NAN, 1.0).is_nan());
        assert_eq!(hypot(f64::NAN, f64::INFINITY), f64::INFINITY);
    }

    #[test]
    fn reads_numbers_as_javascript_does() {
        assert_eq!(number("12"), 12.0);
        assert_eq!(number(""), 0.0);
        assert!(number("inf").is_nan());
        assert!(number("abc").is_nan());
        assert_eq!(number("1e2"), 100.0);
    }
}
