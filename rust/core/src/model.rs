//! The model's outputs, as the trackers take them.

use crate::js;
use crate::labels::{FRAME_LEN, NUM_LABELS, label_of};

/// The labels of the model's classes, in output order
const CLASS_LABELS: [usize; NUM_LABELS] = {
    let letters = b".PNBRQKpnbrqk";
    let mut labels = [0; NUM_LABELS];
    let mut i = 0;
    while i < NUM_LABELS {
        labels[i] = label_of(letters[i]) as usize;
        i += 1;
    }
    labels
};
/// Region corners clockwise from the top left when rank 8 is at the top
pub const CORNERS: [&str; 4] = ["a8", "h8", "h1", "a1"];

/// Probabilities in FEN order (a8..h1) -> a 64x13 frame in square order (a1..h8)
#[must_use]
pub fn to_update(probs: &[f32]) -> Vec<f64> {
    let mut update = vec![0.0f64; FRAME_LEN];
    for i in 0..64 {
        let rank = 7 - i / 8;
        let file = i % 8;
        let square = 8 * rank + file;
        for (j, &label) in CLASS_LABELS.iter().enumerate() {
            update[square * NUM_LABELS + label] = f64::from(probs[i * NUM_LABELS + j]);
        }
    }
    update
}

/// Direction of rank 8 in video pixels, from the attention centroids in FEN order (a8..h1). The centroids are pulled
/// towards the board centre, so only the rank and file directions are used.
#[must_use]
pub fn to_direction(centroids: &[f32], width: f64, height: f64) -> [f64; 2] {
    let mut up = [0.0f64; 2];
    let mut right = [0.0f64; 2];
    for i in 0..64u8 {
        let rank = f64::from(7 - i / 8) - 3.5;
        let file = f64::from(i % 8) - 3.5;
        let x = f64::from(centroids[2 * usize::from(i)]) * width;
        let y = f64::from(centroids[2 * usize::from(i) + 1]) * height;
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
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a whole number of quarter turns, taken modulo 4"
)]
pub fn get_orientation(direction: [f64; 2]) -> [&'static str; 4] {
    // Quarter turns clockwise from rank 8 at the top
    let turns =
        js::round(js::atan2(direction[0], -direction[1]) / (std::f64::consts::PI / 2.0)).rem_euclid(4.0) as usize;
    let mut out = [""; 4];
    for (i, corner) in out.iter_mut().enumerate() {
        *corner = CORNERS[(i + 4 - turns) % 4];
    }
    out
}
