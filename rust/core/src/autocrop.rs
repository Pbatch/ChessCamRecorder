//! Finds the board and keeps a crop around it, for a recorder given no region.
//!
//! With no crop yet, the whole frame is
//! read and the board fitted to it; once a fit is good, the crop is its box padded on every side. A board small in the
//! frame is rarely fitted surely enough from the whole frame, so a rougher fit proposes a crop (propose), the same
//! frame is read again in it, and that read's fit decides. Each read of the crop fits the board again, and the crop
//! moves when the board comes near its edge, drifts or changes size (the camera moved), and is dropped when no board
//! has been fitted for a while (the camera was knocked, or the board taken away).

use crate::fit::{BoardFit, MIN_INLIERS, Roi, bounding_box, convex, good_fit};
use crate::js;

/// Padding of the crop on every side, as a fraction of the board's box (30% in all), as the model was tested with
pub const PAD: f64 = 0.15;
/// Minimum padding above the board as a fraction of board width, so steep side-angle views keep far-rank piece tops in
/// frame
pub const TOP_WIDTH_PAD: f64 = 0.25;
/// The crop moves when a board corner is this close to its edge, as a fraction of its size
pub const EDGE_GAP: f64 = 0.03;
/// or the board's centre has moved this far from where it was when the crop was set, in board widths
pub const MAX_SHIFT: f64 = 0.1;
/// or its width has changed by this factor
pub const MAX_SIZE_CHANGE: f64 = 1.2;
/// Good fits averaged before moving the crop, as one fit is about 0.3 squares out
pub const AVERAGE_FITS: usize = 3;
/// How long without a good fit before the board counts as lost and the whole frame is read again, in ms
pub const LOST_MS: f64 = 3000.0;
/// The most sigma (in squares) a fit of the whole frame may have to propose a crop
pub const PROPOSE_SIGMA: f64 = 1.5;

/// The board's box `b` padded by `pad` of its size on every side, and above by at least `top_width_pad` of its width
#[must_use]
pub fn pad_box(b: Roi, pad: f64, top_width_pad: f64) -> Roi {
    let pad_top = js::max(pad * b.height, top_width_pad * b.width);
    Roi {
        x: b.x - pad * b.width,
        y: b.y - pad_top,
        width: (1.0 + 2.0 * pad) * b.width,
        height: b.height + pad_top + pad * b.height,
    }
}

fn plausible(b: &Roi, width: f64, height: f64) -> bool {
    [b.x, b.y, b.width, b.height].iter().all(|v| v.is_finite())
        && b.width >= 32.0
        && b.height >= 32.0
        && b.width <= 2.0 * width
        && b.height <= 2.0 * height
}

fn average(fits: &[BoardFit]) -> [[f64; 2]; 4] {
    let mut out = [[0.0; 2]; 4];
    for (i, corner) in out.iter_mut().enumerate() {
        for k in 0..2 {
            #[expect(clippy::cast_precision_loss, reason = "at most AVERAGE_FITS fits")]
            let count = fits.len() as f64;
            corner[k] = fits.iter().fold(0.0, |s, f| s + f.corners[i][k]) / count;
        }
    }
    out
}

/// The crop, and what it was set from
#[derive(Clone, Debug, Default)]
pub struct AutoCrop {
    /// The crop read, or None while the board is being looked for in the whole frame
    pub roi: Option<Roi>,
    /// The board's box when the crop was set
    anchor: Option<Roi>,
    recent: Vec<BoardFit>,
    last_good: f64,
}

impl AutoCrop {
    /// A crop that starts by reading the whole frame
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts looking for the board again
    pub fn reset(&mut self) {
        self.roi = None;
        self.anchor = None;
        self.recent.clear();
    }

    /// While the board is being looked for, the crop to read the same frame again in, from a fit of the whole frame
    /// that may be of a board (a looser test than `good_fit`); None otherwise
    #[must_use]
    pub fn propose(&self, fit: Option<&BoardFit>, width: f64, height: f64) -> Option<Roi> {
        let fit = fit?;
        if self.roi.is_some() || fit.inliers < MIN_INLIERS || fit.sigma > PROPOSE_SIGMA || !convex(&fit.corners) {
            return None;
        }
        let b = bounding_box(&fit.corners);
        plausible(&b, width, height).then(|| pad_box(b, PAD, TOP_WIDTH_PAD))
    }

    /// Takes the board fitted to a read of `self.roi` (or of the whole frame, while it is None) at time `now` in ms, in
    /// a video of `width` x `height`. Returns whether the read's pieces can be used: never for a read of the whole
    /// frame, and not for a read of the crop without a good fit.
    pub fn update(&mut self, fit: Option<&BoardFit>, width: f64, height: f64, now: f64) -> bool {
        let good = good_fit(fit) && fit.is_some_and(|f| plausible(&bounding_box(&f.corners), width, height));
        if self.roi.is_none() {
            if good && let Some(fit) = fit {
                self.set_crop(fit.corners, now);
            }
            return false;
        }
        if !good {
            if now - self.last_good > LOST_MS {
                self.reset();
            }
            return false;
        }
        let Some(fit) = fit else { return false };
        self.last_good = now;
        self.recent.push(fit.clone());
        if self.recent.len() > AVERAGE_FITS {
            self.recent.remove(0);
        }
        if self.recent.len() == AVERAGE_FITS {
            let corners = average(&self.recent);
            if self.drifted(&corners) {
                self.set_crop(corners, now);
            }
        }
        true
    }

    fn set_crop(&mut self, corners: [[f64; 2]; 4], now: f64) {
        let anchor = bounding_box(&corners);
        self.anchor = Some(anchor);
        self.roi = Some(pad_box(anchor, PAD, TOP_WIDTH_PAD));
        self.recent.clear();
        self.last_good = now;
    }

    fn drifted(&self, corners: &[[f64; 2]; 4]) -> bool {
        let (Some(roi), Some(anchor)) = (self.roi, self.anchor) else { return false };
        let b = bounding_box(corners);
        let gap = [
            (b.x - roi.x) / roi.width,
            (roi.x + roi.width - b.x - b.width) / roi.width,
            (b.y - roi.y) / roi.height,
            (roi.y + roi.height - b.y - b.height) / roi.height,
        ]
        .into_iter()
        .fold(f64::INFINITY, js::min);
        let shift = js::hypot(
            b.x + b.width / 2.0 - anchor.x - anchor.width / 2.0,
            b.y + b.height / 2.0 - anchor.y - anchor.height / 2.0,
        ) / anchor.width;
        let size = b.width / anchor.width;
        gap < EDGE_GAP || shift > MAX_SHIFT || size > MAX_SIZE_CHANGE || size < 1.0 / MAX_SIZE_CHANGE
    }
}
