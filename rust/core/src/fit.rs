//! Fitting the board to the model's square positions: a homography from board units to video pixels, which gives the
//! board's outer corners even where the model can't see them.
//!
//! Board units: (0, 0) is a8's outer corner, x runs along the files a->h and y along the ranks 8->1, one per square.

use crate::js;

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

/// Where the board is in the video, and how sure the fit is
#[derive(Clone, Debug, PartialEq)]
pub struct BoardFit {
    /// The board's outer corners in video pixels: a8, h8, h1, a1
    pub corners: [[f64; 2]; 4],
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

type Matrix = Vec<Vec<f64>>;

/// Whether the four corners make a convex shape, as a board seen by a camera does: each turn along them is the same way
#[must_use]
pub fn convex(corners: &[[f64; 2]; 4]) -> bool {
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
const OUTER: [[f64; 2]; 4] = [[0.0, 0.0], [8.0, 0.0], [8.0, 8.0], [0.0, 8.0]];

/// Square centres in FEN order (a8..h1), in board units
fn centres() -> [[f64; 2]; 64] {
    let mut out = [[0.0; 2]; 64];
    for i in 0..64u8 {
        out[usize::from(i)] = [f64::from(i % 8) + 0.5, f64::from(i / 8) + 0.5];
    }
    out
}

fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    a.iter()
        .map(|row| (0..b[0].len()).map(|j| row.iter().enumerate().fold(0.0, |sum, (k, v)| sum + v * b[k][j])).collect())
        .collect()
}

#[expect(clippy::many_single_char_names, reason = "a to i are the matrix's entries, as in the textbook formula")]
fn invert3(m: &Matrix) -> Matrix {
    let (a, b, c) = (m[0][0], m[0][1], m[0][2]);
    let (d, e, f) = (m[1][0], m[1][1], m[1][2]);
    let (g, h, i) = (m[2][0], m[2][1], m[2][2]);
    let big_a = e * i - f * h;
    let big_b = -(d * i - f * g);
    let big_c = d * h - e * g;
    let det = a * big_a + b * big_b + c * big_c;
    vec![
        vec![big_a / det, -(b * i - c * h) / det, (b * f - c * e) / det],
        vec![big_b / det, (a * i - c * g) / det, -(a * f - c * d) / det],
        vec![big_c / det, -(a * h - b * g) / det, (a * e - b * d) / det],
    ]
}

/// A point mapped by a homography
#[must_use]
#[expect(clippy::many_single_char_names, reason = "the usual names for a homography's coordinates")]
pub fn project(h: &Matrix, p: [f64; 2]) -> [f64; 2] {
    let [x, y] = p;
    let w = h[2][0] * x + h[2][1] * y + h[2][2];
    [(h[0][0] * x + h[0][1] * y + h[0][2]) / w, (h[1][0] * x + h[1][1] * y + h[1][2]) / w]
}

/// Hartley normalisation: moves the points' mean to the origin and their mean distance from it to sqrt(2)
fn normaliser(points: &[[f64; 2]]) -> Matrix {
    #[expect(clippy::cast_precision_loss, reason = "there are 64 points")]
    let n = points.len() as f64;
    let mx = points.iter().fold(0.0, |s, p| s + p[0]) / n;
    let my = points.iter().fold(0.0, |s, p| s + p[1]) / n;
    let mean = points.iter().fold(0.0, |s, p| s + js::hypot(p[0] - mx, p[1] - my)) / n;
    let s = std::f64::consts::SQRT_2 / js::or(mean, 1.0);
    vec![vec![s, 0.0, -s * mx], vec![0.0, s, -s * my], vec![0.0, 0.0, 1.0]]
}

/// The unit eigenvector of a symmetric matrix with the smallest eigenvalue, by Jacobi rotations
#[expect(clippy::many_single_char_names, reason = "the usual names in the Jacobi eigenvalue algorithm")]
fn smallest_eigenvector(input: &Matrix) -> Vec<f64> {
    let n = input.len();
    let mut a = input.clone();
    let mut v: Matrix = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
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
                let t = js::sign(js::or(theta, 1.0)) / (theta.abs() + (theta * theta + 1.0).sqrt());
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
    v.iter().map(|row| row[best]).collect()
}

/// The homography taking the square centres to `points` that best fits them weighted by `weights` (direct linear
/// transform, on normalised points)
#[expect(clippy::many_single_char_names, reason = "the usual names in the direct linear transform")]
fn weighted_homography(points: &[[f64; 2]], weights: &[f64]) -> Matrix {
    let centres = centres();
    let ta = normaliser(&centres);
    let tb = normaliser(points);
    let mut ata: Matrix = vec![vec![0.0; 9]; 9];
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
    let hn: Matrix = vec![hv[0..3].to_vec(), hv[3..6].to_vec(), hv[6..9].to_vec()];
    let h = multiply(&multiply(&invert3(&tb), &hn), &ta);
    let scale = h[2][2];
    h.iter().map(|row| row.iter().map(|value| value / scale).collect()).collect()
}

/// Fits the board to the model's square positions, (x, y, sigma) per square in FEN order in [0, 1] input coordinates,
/// from a read of `rect` of the video (in video pixels). None when no board can be fitted.
#[must_use]
pub fn fit_board(positions: &[f32], rect: Roi) -> Option<BoardFit> {
    let mut points: Vec<[f64; 2]> = Vec::with_capacity(64);
    let mut sigmas: Vec<f64> = Vec::with_capacity(64);
    let scale = f64::midpoint(rect.width, rect.height);
    for i in 0..64 {
        points.push([
            rect.x + f64::from(positions[3 * i]) * rect.width,
            rect.y + f64::from(positions[3 * i + 1]) * rect.height,
        ]);
        sigmas.push(js::max(f64::from(positions[3 * i + 2]) * scale, 1e-6));
    }
    if !points.iter().all(|p| p.iter().all(|v| v.is_finite())) || !sigmas.iter().all(|s| s.is_finite()) {
        return None;
    }
    let centres = centres();
    let mut weights: Vec<f64> = sigmas.iter().map(|s| 1.0 / s).collect();
    let mut h: Matrix = Vec::new();
    let mut residuals: Vec<f64> = Vec::new();
    for _ in 0..ITERATIONS {
        h = weighted_homography(&points, &weights);
        residuals = centres
            .iter()
            .enumerate()
            .map(|(k, &c)| {
                let [x, y] = project(&h, c);
                js::hypot(x - points[k][0], y - points[k][1]) / sigmas[k]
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
    let corners: [[f64; 2]; 4] = OUTER.map(|c| project(&h, c));
    if !corners.iter().all(|c| c.iter().all(|v| v.is_finite())) {
        return None;
    }
    let side = (0..4).fold(0.0, |sum, i| {
        let (c, n) = (corners[i], corners[(i + 1) % 4]);
        sum + js::hypot(n[0] - c[0], n[1] - c[1])
    }) / 32.0;
    let mut sorted = sigmas.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let sigma = f64::midpoint(sorted[31], sorted[32]) / side;
    #[expect(clippy::cast_possible_truncation, reason = "of 64 squares")]
    let inliers = residuals.iter().filter(|&&r| r < INLIER_SIGMAS).count() as u32;
    Some(BoardFit { corners, inliers, sigma })
}

/// The rectangle around a board's corners
pub fn bounding_box(corners: &[[f64; 2]; 4]) -> Roi {
    let xs = corners.map(|c| c[0]);
    let ys = corners.map(|c| c[1]);
    let x = xs.iter().copied().fold(f64::INFINITY, js::min);
    let y = ys.iter().copied().fold(f64::INFINITY, js::min);
    let max_x = xs.iter().copied().fold(f64::NEG_INFINITY, js::max);
    let max_y = ys.iter().copied().fold(f64::NEG_INFINITY, js::max);
    Roi { x, y, width: max_x - x, height: max_y - y }
}

/// Direction of rank 8 in video pixels, from the board's corners
#[must_use]
pub fn board_direction(corners: &[[f64; 2]; 4]) -> [f64; 2] {
    let [a8, h8, h1, a1] = *corners;
    let up = [(a8[0] + h8[0] - h1[0] - a1[0]) / 2.0, (a8[1] + h8[1] - h1[1] - a1[1]) / 2.0];
    let norm = js::or(js::hypot(up[0], up[1]), 1.0);
    [up[0] / norm, up[1] / norm]
}

/// A homography as the flat row-major 9 values it is passed around as
#[must_use]
pub fn matrix(values: &[f64]) -> Matrix {
    vec![values[0..3].to_vec(), values[3..6].to_vec(), values[6..9].to_vec()]
}
