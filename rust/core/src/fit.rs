//! Fitting the board to the model's square positions: a homography from board units to video pixels, which gives the
//! board's outer corners even where the model can't see them.
//!
//! Board units: (0, 0) is a8's outer corner, x runs along the files a->h and y along the ranks 8->1, one per square.

/// A region of the video, in video pixels
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Roi {
    /// The left edge
    pub x: f64,
    /// The top edge
    pub y: f64,
    /// The width
    pub width: f64,
    /// The height
    pub height: f64,
}

/// A point, or a direction, as x, y
pub type Point = [f64; 2];

/// A homography, row by row
pub type Homography = [[f64; 3]; 3];

/// Where the board is in the video, and how sure the fit is
#[derive(Clone, Debug, PartialEq)]
pub struct BoardFit {
    /// The board's outer corners in video pixels: a8, h8, h1, a1
    pub corners: [Point; 4],
    /// Squares whose position agrees with the fitted board, of 64. Few agree when a hand covers the board.
    pub inliers: u32,
    /// How sure the model is of where the squares are: their median sigma, in squares of the fitted board
    pub sigma: f64,
}

/// Squares that must agree with a fit for it to count, of 64
pub const MIN_INLIERS: u32 = 40;
/// The most sigma (in squares) a fit may have to count
pub const MAX_SIGMA: f64 = 0.6;
/// A square agrees with the fit when it is within this many of its own sigmas of where the fit puts it
const INLIER_SIGMAS: f64 = 3.0;
/// Reweighting rounds of the robust fit
const ITERATIONS: usize = 10;
/// Cauchy scale, in sigmas: a square this far off counts half
const CAUCHY_SCALE: f64 = 2.0;

/// Whether the four corners make a convex shape, as a board seen by a camera does: each turn along them is the same way
#[must_use]
pub fn convex(corners: &[Point; 4]) -> bool {
    let turns: Vec<f64> = (0..4)
        .map(|i| {
            let c = corners[i];
            let b = corners[(i + 1) % 4];
            let d = corners[(i + 2) % 4];
            (b[0] - c[0]) * (d[1] - b[1]) - (b[1] - c[1]) * (d[0] - b[0])
        })
        .collect();
    turns.iter().all(|&t| t > 0.0) || turns.iter().all(|&t| t < 0.0)
}

/// Whether a fit is surely of a board: most squares agree with it, the model is sure where they are, and it is the
/// shape of one
#[must_use]
pub fn good_fit(fit: Option<&BoardFit>) -> bool {
    fit.is_some_and(|fit| fit.inliers >= MIN_INLIERS && fit.sigma <= MAX_SIGMA && convex(&fit.corners))
}

/// Board corners, clockwise from a8's, in board units
const OUTER: [Point; 4] = [[0.0, 0.0], [8.0, 0.0], [8.0, 8.0], [0.0, 8.0]];

/// Square centres in FEN order (a8..h1), in board units
fn centres() -> [Point; 64] {
    let mut out = [[0.0; 2]; 64];
    for i in 0..64u8 {
        out[usize::from(i)] = [f64::from(i % 8) + 0.5, f64::from(i / 8) + 0.5];
    }
    out
}

fn multiply(a: &Homography, b: &Homography) -> Homography {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

#[expect(clippy::many_single_char_names, reason = "a to i are the matrix's entries, as in the textbook formula")]
fn invert3(m: &Homography) -> Homography {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let big_a = e * i - f * h;
    let big_b = -(d * i - f * g);
    let big_c = d * h - e * g;
    let det = a * big_a + b * big_b + c * big_c;
    [
        [big_a / det, -(b * i - c * h) / det, (b * f - c * e) / det],
        [big_b / det, (a * i - c * g) / det, -(a * f - c * d) / det],
        [big_c / det, -(a * h - b * g) / det, (a * e - b * d) / det],
    ]
}

/// A point mapped by a homography
#[must_use]
#[expect(clippy::many_single_char_names, reason = "the usual names for a homography's coordinates")]
pub fn project(h: &Homography, p: Point) -> Point {
    let [x, y] = p;
    let w = h[2][0] * x + h[2][1] * y + h[2][2];
    [(h[0][0] * x + h[0][1] * y + h[0][2]) / w, (h[1][0] * x + h[1][1] * y + h[1][2]) / w]
}

/// Hartley normalisation: moves the points' mean to the origin and their mean distance from it to sqrt(2)
fn normaliser(points: &[Point]) -> Homography {
    #[expect(clippy::cast_precision_loss, reason = "there are 64 points")]
    let n = points.len() as f64;
    let mx = points.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = points.iter().map(|p| p[1]).sum::<f64>() / n;
    let mean = points.iter().map(|p| (p[0] - mx).hypot(p[1] - my)).sum::<f64>() / n;
    let s = std::f64::consts::SQRT_2 / if mean > 0.0 { mean } else { 1.0 };
    [[s, 0.0, -s * mx], [0.0, s, -s * my], [0.0, 0.0, 1.0]]
}

/// The unit eigenvector of a symmetric matrix with the smallest eigenvalue, by Jacobi rotations
#[expect(clippy::many_single_char_names, reason = "the usual names in the Jacobi eigenvalue algorithm")]
fn smallest_eigenvector<const N: usize>(input: &[[f64; N]; N]) -> [f64; N] {
    let n = N;
    let mut a = *input;
    let mut v: [[f64; N]; N] = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }));
    for _ in 0..50 {
        let mut off = 0.0;
        for p in 0..n {
            for q in p + 1..n {
                off += a[p][q] * a[p][q];
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let sign = if theta < 0.0 { -1.0 } else { 1.0 };
                let t = sign / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k][p], v[k][q]);
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut best = 0;
    for i in 1..n {
        if a[i][i] < a[best][best] {
            best = i;
        }
    }
    v.map(|row| row[best])
}

/// The homography taking the square centres to `points` that best fits them weighted by `weights` (direct linear
/// transform, on normalised points)
#[expect(clippy::many_single_char_names, reason = "the usual names in the direct linear transform")]
fn weighted_homography(points: &[Point], weights: &[f64]) -> Homography {
    let centres = centres();
    let ta = normaliser(&centres);
    let tb = normaliser(points);
    let mut ata = [[0.0f64; 9]; 9];
    let mut add_row = |row: [f64; 9]| {
        for i in 0..9 {
            for j in i..9 {
                ata[i][j] += row[i] * row[j];
            }
        }
    };
    for k in 0..64 {
        let [x, y] = project(&ta, centres[k]);
        let [u, v] = project(&tb, points[k]);
        let w = weights[k];
        add_row([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u].map(|value| w * value));
        add_row([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, -v].map(|value| w * value));
    }
    for i in 0..9 {
        for j in 0..i {
            ata[i][j] = ata[j][i];
        }
    }
    let hv = smallest_eigenvector(&ata);
    let hn = [[hv[0], hv[1], hv[2]], [hv[3], hv[4], hv[5]], [hv[6], hv[7], hv[8]]];
    let h = multiply(&multiply(&invert3(&tb), &hn), &ta);
    let scale = h[2][2];
    h.map(|row| row.map(|value| value / scale))
}

/// Fits the board to the model's square positions, (x, y, sigma) per square in FEN order in [0, 1] input coordinates,
/// from a read of `rect` of the video (in video pixels). None when no board can be fitted.
#[must_use]
pub fn fit_board(positions: &[f32], rect: Roi) -> Option<BoardFit> {
    if !positions[..64 * 3].iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut points: Vec<Point> = Vec::with_capacity(64);
    let mut sigmas: Vec<f64> = Vec::with_capacity(64);
    let scale = f64::midpoint(rect.width, rect.height);
    for i in 0..64 {
        points.push([
            rect.x + f64::from(positions[3 * i]) * rect.width,
            rect.y + f64::from(positions[3 * i + 1]) * rect.height,
        ]);
        sigmas.push((f64::from(positions[3 * i + 2]) * scale).max(1e-6));
    }
    if !points.iter().flatten().all(|v| v.is_finite()) || !sigmas.iter().all(|s| s.is_finite()) {
        return None;
    }
    let centres = centres();
    let mut weights: Vec<f64> = sigmas.iter().map(|s| 1.0 / s).collect();
    let mut h: Homography = [[0.0; 3]; 3];
    let mut residuals: Vec<f64> = Vec::new();
    for _ in 0..ITERATIONS {
        h = weighted_homography(&points, &weights);
        residuals = centres
            .iter()
            .enumerate()
            .map(|(k, &c)| {
                let [x, y] = project(&h, c);
                (x - points[k][0]).hypot(y - points[k][1]) / sigmas[k]
            })
            .collect();
        weights = residuals
            .iter()
            .enumerate()
            .map(|(k, &r)| {
                let ratio = r / CAUCHY_SCALE;
                (1.0 / sigmas[k]) / (1.0 + ratio * ratio)
            })
            .collect();
    }
    let corners = OUTER.map(|c| project(&h, c));
    if !corners.iter().all(|c| c.iter().all(|v| v.is_finite())) {
        return None;
    }
    let side = (0..4).fold(0.0, |sum, i| {
        let (c, n) = (corners[i], corners[(i + 1) % 4]);
        sum + (n[0] - c[0]).hypot(n[1] - c[1])
    }) / 32.0;
    let mut sorted = sigmas.clone();
    sorted.sort_by(f64::total_cmp);
    let sigma = f64::midpoint(sorted[31], sorted[32]) / side;
    #[expect(clippy::cast_possible_truncation, reason = "of 64 squares")]
    let inliers = residuals.iter().filter(|&&r| r < INLIER_SIGMAS).count() as u32;
    Some(BoardFit { corners, inliers, sigma })
}

/// The rectangle around a board's corners
#[must_use]
pub fn bounding_box(corners: &[Point; 4]) -> Roi {
    let xs = corners.map(|c| c[0]);
    let ys = corners.map(|c| c[1]);
    let x = xs.into_iter().fold(f64::INFINITY, f64::min);
    let y = ys.into_iter().fold(f64::INFINITY, f64::min);
    let max_x = xs.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let max_y = ys.into_iter().fold(f64::NEG_INFINITY, f64::max);
    Roi { x, y, width: max_x - x, height: max_y - y }
}

/// Direction of rank 8 in video pixels, from the board's corners
#[must_use]
pub fn board_direction(corners: &[Point; 4]) -> Point {
    let [a8, h8, h1, a1] = *corners;
    unit([(a8[0] + h8[0] - h1[0] - a1[0]) / 2.0, (a8[1] + h8[1] - h1[1] - a1[1]) / 2.0])
}

/// A direction scaled to length 1, or left as it is if it has no length
#[must_use]
pub fn unit(p: Point) -> Point {
    let norm = p[0].hypot(p[1]);
    if norm > 0.0 { [p[0] / norm, p[1] / norm] } else { p }
}

/// A homography from the 9 values it is passed around as, row by row
#[must_use]
pub const fn homography(values: &[f64]) -> Homography {
    [[values[0], values[1], values[2]], [values[3], values[4], values[5]], [values[6], values[7], values[8]]]
}
