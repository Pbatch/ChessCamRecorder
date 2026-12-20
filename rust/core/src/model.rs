//! The model's outputs, as the trackers take them.

use crate::js;
use crate::labels::{FRAME_LEN, NUM_LABELS, letter_to_label};

/// The model's classes, in output order
const CLASS_SYMBOLS: &str = ".PNBRQKpnbrqk";
/// Region corners clockwise from the top left when rank 8 is at the top
pub const CORNERS: [&str; 4] = ["a8", "h8", "h1", "a1"];

/// Probabilities in FEN order (a8..h1) -> a 64x13 frame in square order (a1..h8)
pub fn to_update(probs: &[f32]) -> Vec<f64> {
    let labels: Vec<usize> = CLASS_SYMBOLS.chars().map(|c| letter_to_label(c).unwrap() as usize).collect();
    let mut update = vec![0.0f64; FRAME_LEN];
    for i in 0..64 {
        let rank = 7 - i / 8;
        let file = i % 8;
        let square = 8 * rank + file;
        for (j, &label) in labels.iter().enumerate() {
            update[square * NUM_LABELS + label] = probs[i * labels.len() + j] as f64;
        }
    }
    update
}

/// Direction of rank 8 in video pixels, from the attention centroids in FEN order (a8..h1). The centroids are pulled
/// towards the board centre, so only the rank and file directions are used.
pub fn to_direction(centroids: &[f32], width: f64, height: f64) -> [f64; 2] {
    let mut up = [0.0f64; 2];
    let mut right = [0.0f64; 2];
    for i in 0..64 {
        let rank = (7 - (i / 8) as i32) as f64 - 3.5;
        let file = (i % 8) as f64 - 3.5;
        let x = centroids[2 * i] as f64 * width;
        let y = centroids[2 * i + 1] as f64 * height;
        up[0] += rank * x;
        up[1] += rank * y;
        right[0] += file * x;
        right[1] += file * y;
    }
    // Camera images are never mirrored, so the a->h direction turned 90 degrees anticlockwise is also rank 8
    let up_norm = js::or(js::hypot(up[0], up[1]), 1.0);
    let right_norm = js::or(js::hypot(right[0], right[1]), 1.0);
    [up[0] / up_norm + right[1] / right_norm, up[1] / up_norm - right[0] / right_norm]
}

/// Rank 8 direction -> square names of the region corners, clockwise from the top left
pub fn get_orientation(direction: [f64; 2]) -> [&'static str; 4] {
    // Quarter turns clockwise from rank 8 at the top
    let turns = js::round(js::atan2(direction[0], -direction[1]) / (std::f64::consts::PI / 2.0)) as i64;
    let mut out = [""; 4];
    for (i, corner) in out.iter_mut().enumerate() {
        *corner = CORNERS[((i as i64 - turns) % 4 + 4) as usize % 4];
    }
    out
}
