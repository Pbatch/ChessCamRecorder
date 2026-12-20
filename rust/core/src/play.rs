//! Learned streaming play-mode move tracker (`SymmetricSquareScorer` + dt, 5,357 params).
//!
//! Runs a shared
//! per-(square, class) GRU continuously across frames and scores all legal moves with a piece-identity-invariant
//! readout and leave-one-out competitor comparison.
//!
//! The TypeScript kept its state in `Float32Arrays` but computed in doubles, so this keeps f32 storage and computes in
//! f64, rounding on each store, to give the same probabilities to the bit.
#![expect(clippy::cast_possible_truncation, reason = "each store rounds to f32, as the TypeScript's Float32Arrays did")]
#![expect(clippy::cast_precision_loss, reason = "counts of squares and moves are small")]

use crate::beam::{TrackedGame, TrackedMove};
use crate::board::Color;
use crate::game_board::{GameBoard, make_board};
use crate::js;
use crate::labels::{EMPTY, FRAME_LEN, NUM_LABELS, labels_of};
use crate::position::PositionError;
use crate::san::make_san;

const NUM_SQUARES: usize = 64;
const EPS: f64 = 1e-6;
const LN_EPS: f64 = 1e-5;
const D_CELL: usize = 8;
const D_SQ: usize = 16;
const D_OTHER: usize = 4;
const D_CHG: usize = 24;
const D_CAND: usize = 32;
const D_HEAD: usize = 16;
const INV_SQRT2: f64 = 1.0 / std::f64::consts::SQRT_2;

/// The weights' tensors, in this order, as exported from the checkpoint
pub const TENSOR_NAMES: [&str; 26] = [
    "cell_in.0.weight",
    "cell_in.0.bias",
    "cell_gru.weight_ih_l0",
    "cell_gru.weight_hh_l0",
    "cell_gru.bias_ih_l0",
    "cell_gru.bias_hh_l0",
    "sq_board.0.weight",
    "sq_board.0.bias",
    "sq_board.1.weight",
    "sq_board.1.bias",
    "other_proj.weight",
    "other_proj.bias",
    "chg_mlp.0.weight",
    "chg_mlp.0.bias",
    "chg_mlp.1.weight",
    "chg_mlp.1.bias",
    "cand_mlp.0.weight",
    "cand_mlp.0.bias",
    "cand_mlp.1.weight",
    "cand_mlp.1.bias",
    "head.0.weight",
    "head.0.bias",
    "head.1.weight",
    "head.1.bias",
    "head.3.weight",
    "head.3.bias",
];

/// The tracker's network
#[derive(Clone, Debug)]
pub struct PlayWeights {
    /// Whether the cells take the time since the last frame as an input
    pub use_dt: bool,
    /// The tensors, in `TENSOR_NAMES` order
    pub tensors: Vec<Vec<f32>>,
}

impl PlayWeights {
    /// The weights play mode ships with (`data/play_weights.bin`, written from src/vision/playWeights.ts by
    /// scripts/export-play-weights.mjs)
    #[must_use]
    pub fn default_weights() -> Self {
        static BYTES: &[u8] = include_bytes!("../data/play_weights.bin");
        let word = |i: usize| [BYTES[4 * i], BYTES[4 * i + 1], BYTES[4 * i + 2], BYTES[4 * i + 3]];
        let count = u32::from_le_bytes(word(0)) as usize;
        let mut offset = 1 + count;
        let tensors = (1..=count)
            .map(|i| {
                let length = u32::from_le_bytes(word(i)) as usize;
                let tensor = (offset..offset + length).map(|j| f32::from_le_bytes(word(j))).collect();
                offset += length;
                tensor
            })
            .collect();
        Self { use_dt: true, tensors }
    }
}

/// Play mode's operating point: how sure it must be of a move
pub const DEFAULT_TAU: f64 = 0.95;
/// and for how many more frames
pub const DEFAULT_HOLD: u32 = 0;

/// When the tracker plays a move
#[derive(Clone, Copy, Debug)]
pub struct PlayOptions {
    /// The side the user plays, or None for whichever side is to move
    pub color: Option<Color>,
    /// How sure the tracker must be of a move to play it
    pub tau: f64,
    /// For how many more frames it must stay that sure
    pub hold: u32,
}

struct Candidate {
    san: Option<String>,
    kind: u8,
    is_special: f64,
    sq: Vec<usize>,
    lbl: Vec<u8>,
}

// Abramowitz & Stegun 7.1.26 erf approximation (max error ~1.5e-7)
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592)
            * t
            * js::exp(-ax * ax);
    sign * y
}

fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x * INV_SQRT2))
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + js::exp(-x))
}

/// A linear layer, then `LayerNorm` and GELU, from `inp` into `out[offset..offset + out_dim]`
#[expect(clippy::too_many_arguments, reason = "the layer's tensors and sizes, as the TypeScript passed them")]
fn linear_layer_norm_gelu(
    inp: &[f32],
    in_dim: usize,
    w: &[f32],
    b: &[f32],
    ln_w: &[f32],
    ln_b: &[f32],
    out: &mut [f32],
    offset: usize,
    out_dim: usize,
) {
    let mut mean = 0.0f64;
    for o in 0..out_dim {
        let mut sum = f64::from(b[o]);
        let row = o * in_dim;
        for i in 0..in_dim {
            sum += f64::from(w[row + i]) * f64::from(inp[i]);
        }
        out[offset + o] = sum as f32;
        mean += sum;
    }
    mean /= out_dim as f64;
    let mut variance = 0.0f64;
    for o in 0..out_dim {
        let d = f64::from(out[offset + o]) - mean;
        variance += d * d;
    }
    let inv_std = 1.0 / (variance / out_dim as f64 + LN_EPS).sqrt();
    for o in 0..out_dim {
        let normed = (f64::from(out[offset + o]) - mean) * inv_std * f64::from(ln_w[o]) + f64::from(ln_b[o]);
        out[offset + o] = gelu(normed) as f32;
    }
}

#[inline]
fn log_eps(p: f64) -> f64 {
    js::ln(js::max(p, EPS))
}

/// Plays the user's move once it is certain, for play mode
pub struct PlayTracker {
    weights: PlayWeights,
    color: Option<Color>,
    tau: f64,
    hold: u32,

    h_cell: Vec<f32>,
    last_time_ms: Option<f64>,

    known_moves: Option<String>,
    start_fen: String,
    turn: Color,
    root: [u8; 64],
    candidates: Vec<Candidate>,
    has_behind: bool,
    done: bool,
    streak: u32,
    streak_san: Option<String>,
}

impl PlayTracker {
    /// A tracker that starts from the game of its first frame
    #[must_use]
    pub fn new(weights: PlayWeights, options: PlayOptions) -> Self {
        Self {
            weights,
            color: options.color,
            tau: options.tau,
            hold: options.hold,
            h_cell: vec![0.0; NUM_SQUARES * NUM_LABELS * D_CELL],
            last_time_ms: None,
            known_moves: None,
            start_fen: String::new(),
            turn: Color::White,
            root: [EMPTY; 64],
            candidates: Vec::new(),
            has_behind: false,
            done: false,
            streak: 0,
            streak_san: None,
        }
    }

    fn t(&self, index: usize) -> &[f32] {
        &self.weights.tensors[index]
    }

    /// The side the user plays, or None for whichever side is to move
    pub const fn set_color(&mut self, color: Option<Color>) {
        self.color = color;
    }

    /// Forgets every frame, and starts again from the game of the next
    pub fn reset(&mut self) {
        self.h_cell.fill(0.0);
        self.last_time_ms = None;
        self.known_moves = None;
        self.done = false;
        self.streak = 0;
        self.streak_san = None;
    }

    /// `update` is a 64x13 frame in square order, `now` its time in ms, and `game` the game as it is now. Returns the
    /// game with the user's move, once the tracker is sure of it.
    ///
    /// # Errors
    ///
    /// If the game's start FEN can't be read or isn't a legal position
    pub fn update(
        &mut self,
        update: &[f64],
        now: f64,
        game: TrackedGame,
    ) -> Result<Option<TrackedMove>, PositionError> {
        if self.known_moves.is_none() || game.start != self.start_fen || self.known_moves.as_deref() != Some(game.moves)
        {
            self.restart(&game)?;
        }

        match self.last_time_ms {
            None => {
                // Warm up per-(square, class) GRU from zero to the initial board's resting state
                for _ in 0..16 {
                    self.step_cells(update, 0.25);
                }
                self.last_time_ms = Some(now);
            }
            Some(last) => {
                let dt = js::min(js::max((now - last) / 1000.0, 0.0), 2.0);
                self.last_time_ms = Some(now);
                self.step_cells(update, dt);
            }
        }

        let waiting = self.done || self.color.is_some_and(|color| self.turn != color);
        let c_count = self.candidates.len();
        if waiting || c_count <= 1 {
            self.streak = 0;
            self.streak_san = None;
            return Ok(None);
        }

        let probs = self.score_candidates(update);
        let move_start = if self.has_behind { 2 } else { 1 };
        if move_start >= c_count {
            return Ok(None);
        }
        let mut best = move_start;
        for i in move_start + 1..c_count {
            if probs[i] > probs[best] {
                best = i;
            }
        }
        if f64::from(probs[best]) < self.tau {
            self.streak = 0;
            self.streak_san = None;
            return Ok(None);
        }
        let Some(san) = self.candidates[best].san.clone() else { return Ok(None) };
        self.streak = if self.streak_san.as_ref() == Some(&san) { self.streak + 1 } else { 1 };
        self.streak_san = Some(san.clone());
        if self.streak <= self.hold {
            return Ok(None);
        }
        self.streak = 0;
        self.streak_san = None;
        self.done = true;

        let mut board = make_board(self.known_moves.as_deref().unwrap_or(""), &self.start_fen)?;
        let mut times: Vec<Option<f64>> = vec![None; board.history.len()];
        board.play_san(&san);
        times.push(Some(now));
        self.known_moves = Some(board.moves());
        Ok(Some(TrackedMove { board, times }))
    }

    #[expect(clippy::similar_names, reason = "gi and gh, the GRU's input and hidden gates, as PyTorch names them")]
    fn step_cells(&mut self, update: &[f64], dt: f64) {
        let in_dim = if self.weights.use_dt { 3 } else { 2 };
        let use_dt = self.weights.use_dt;
        let mut x_cell = [0.0f32; D_CELL];
        let mut gi = [0.0f32; 3 * D_CELL];
        let mut gh = [0.0f32; 3 * D_CELL];
        let tensors = &self.weights.tensors;
        let (cell_in_w, cell_in_b) = (&tensors[0], &tensors[1]);
        let (gru_wih, gru_whh, gru_bih, gru_bhh) = (&tensors[2], &tensors[3], &tensors[4], &tensors[5]);
        let h_cell = &mut self.h_cell;

        for sq in 0..NUM_SQUARES {
            for lbl in 0..NUM_LABELS {
                let p = update[sq * NUM_LABELS + lbl];
                let lp = log_eps(p);
                for d in 0..D_CELL {
                    let w_off = d * in_dim;
                    let mut v = f64::from(cell_in_b[d])
                        + f64::from(cell_in_w[w_off]) * p
                        + f64::from(cell_in_w[w_off + 1]) * lp;
                    if use_dt {
                        v += f64::from(cell_in_w[w_off + 2]) * dt;
                    }
                    x_cell[d] = gelu(v) as f32;
                }

                let h_off = (sq * NUM_LABELS + lbl) * D_CELL;
                for g in 0..3 * D_CELL {
                    let mut si = f64::from(gru_bih[g]);
                    let mut sh = f64::from(gru_bhh[g]);
                    let r_off = g * D_CELL;
                    for k in 0..D_CELL {
                        si += f64::from(gru_wih[r_off + k]) * f64::from(x_cell[k]);
                        sh += f64::from(gru_whh[r_off + k]) * f64::from(h_cell[h_off + k]);
                    }
                    gi[g] = si as f32;
                    gh[g] = sh as f32;
                }

                for d in 0..D_CELL {
                    let r = sigmoid(f64::from(gi[d]) + f64::from(gh[d]));
                    let z = sigmoid(f64::from(gi[D_CELL + d]) + f64::from(gh[D_CELL + d]));
                    let n = js::tanh(f64::from(gi[2 * D_CELL + d]) + r * f64::from(gh[2 * D_CELL + d]));
                    h_cell[h_off + d] = ((1.0 - z) * n + z * f64::from(h_cell[h_off + d])) as f32;
                }
            }
        }
    }

    #[expect(clippy::too_many_lines, reason = "keeps the TypeScript's forward pass line for line")]
    #[expect(clippy::similar_names, reason = "p_ and lp_ are a probability and its log")]
    fn score_candidates(&self, update: &[f64]) -> Vec<f32> {
        let h_cell = &self.h_cell;
        let root = &self.root;
        let row = |sq: usize, lbl: usize| update[sq * NUM_LABELS + lbl];
        let mut sq_state = vec![0.0f32; NUM_SQUARES * D_SQ];
        let mut sq_sum_all = [0.0f32; D_SQ];
        let mut other_feat = vec![0.0f32; NUM_SQUARES * D_OTHER];
        let mut sq_in = [0.0f32; D_CELL + 3];

        for sq in 0..NUM_SQUARES {
            let mut ent = 0.0f64;
            for lbl in 0..NUM_LABELS {
                let p = row(sq, lbl);
                ent -= p * log_eps(p);
            }
            let r_lbl = root[sq] as usize;
            let p_root = row(sq, r_lbl);
            let lp_root = log_eps(p_root);
            let h_off = (sq * NUM_LABELS + r_lbl) * D_CELL;
            sq_in[..D_CELL].copy_from_slice(&h_cell[h_off..h_off + D_CELL]);
            sq_in[D_CELL] = p_root as f32;
            sq_in[D_CELL + 1] = lp_root as f32;
            sq_in[D_CELL + 2] = ent as f32;

            let s_off = sq * D_SQ;
            linear_layer_norm_gelu(
                &sq_in,
                D_CELL + 3,
                self.t(6),
                self.t(7),
                self.t(8),
                self.t(9),
                &mut sq_state,
                s_off,
                D_SQ,
            );
            for d in 0..D_SQ {
                sq_sum_all[d] = (f64::from(sq_sum_all[d]) + f64::from(sq_state[s_off + d])) as f32;
            }
            let o_off = sq * D_OTHER;
            let (other_w, other_b) = (self.t(10), self.t(11));
            for o in 0..D_OTHER {
                let mut sum = f64::from(other_b[o]);
                let w_off = o * D_SQ;
                for d in 0..D_SQ {
                    sum += f64::from(other_w[w_off + d]) * f64::from(sq_state[s_off + d]);
                }
                other_feat[o_off + o] = sum as f32;
            }
        }

        let c_count = self.candidates.len();
        let mut cand_h = vec![0.0f32; c_count * D_CAND];
        let mut chg_in = [0.0f32; D_CELL * 2 + 6];
        let mut chg_out = [0.0f32; D_CHG];
        let mut chg_mean = [0.0f32; D_CHG];
        let mut chg_min = [0.0f32; D_CHG];
        let mut chg_sq_sum = [0.0f32; D_SQ];
        let mut cand_in = [0.0f32; D_CHG * 2 + D_SQ + D_OTHER + 4];

        for (c, cand) in self.candidates.iter().enumerate() {
            let m = cand.sq.len();
            chg_mean.fill(0.0);
            chg_sq_sum.fill(0.0);
            if m > 0 {
                chg_min.fill(1e9);
                for k in 0..m {
                    let sq = cand.sq[k];
                    let lbl = cand.lbl[k] as usize;
                    let r_lbl = root[sq] as usize;
                    let p_after = row(sq, lbl);
                    let lp_after = log_eps(p_after);
                    let p_root = row(sq, r_lbl);
                    let lp_root = log_eps(p_root);
                    let h_after_off = (sq * NUM_LABELS + lbl) * D_CELL;
                    let h_root_off = (sq * NUM_LABELS + r_lbl) * D_CELL;
                    chg_in[..D_CELL].copy_from_slice(&h_cell[h_after_off..h_after_off + D_CELL]);
                    chg_in[D_CELL..2 * D_CELL].copy_from_slice(&h_cell[h_root_off..h_root_off + D_CELL]);
                    chg_in[2 * D_CELL] = p_after as f32;
                    chg_in[2 * D_CELL + 1] = lp_after as f32;
                    chg_in[2 * D_CELL + 2] = p_root as f32;
                    chg_in[2 * D_CELL + 3] = lp_root as f32;
                    chg_in[2 * D_CELL + 4] = (lp_after - lp_root) as f32;
                    chg_in[2 * D_CELL + 5] = if lbl == usize::from(EMPTY) { 1.0 } else { 0.0 };

                    linear_layer_norm_gelu(
                        &chg_in,
                        D_CELL * 2 + 6,
                        self.t(12),
                        self.t(13),
                        self.t(14),
                        self.t(15),
                        &mut chg_out,
                        0,
                        D_CHG,
                    );
                    for d in 0..D_CHG {
                        chg_mean[d] = (f64::from(chg_mean[d]) + f64::from(chg_out[d])) as f32;
                        if chg_out[d] < chg_min[d] {
                            chg_min[d] = chg_out[d];
                        }
                    }
                    let s_off = sq * D_SQ;
                    for d in 0..D_SQ {
                        chg_sq_sum[d] = (f64::from(chg_sq_sum[d]) + f64::from(sq_state[s_off + d])) as f32;
                    }
                }
                let inv_m = 1.0 / m as f64;
                for d in 0..D_CHG {
                    chg_mean[d] = (f64::from(chg_mean[d]) * inv_m) as f32;
                }
            } else {
                chg_min.fill(0.0);
            }

            let mut off = 0;
            for d in 0..D_CHG {
                cand_in[off] = chg_mean[d];
                off += 1;
            }
            for d in 0..D_CHG {
                cand_in[off] = chg_min[d];
                off += 1;
            }
            let inv_other = 1.0 / js::max((NUM_SQUARES - m) as f64, 1.0);
            for d in 0..D_SQ {
                cand_in[off] = ((f64::from(sq_sum_all[d]) - f64::from(chg_sq_sum[d])) * inv_other) as f32;
                off += 1;
            }
            for o in 0..D_OTHER {
                let mut best = -1e9f64;
                for sq in 0..NUM_SQUARES {
                    if !cand.sq.contains(&sq) {
                        let v = f64::from(other_feat[sq * D_OTHER + o]);
                        if v > best {
                            best = v;
                        }
                    }
                }
                cand_in[off] = best as f32;
                off += 1;
            }
            cand_in[off] = if cand.kind == 0 { 1.0 } else { 0.0 };
            cand_in[off + 1] = if cand.kind == 1 { 1.0 } else { 0.0 };
            cand_in[off + 2] = if cand.kind == 2 { 1.0 } else { 0.0 };
            cand_in[off + 3] = cand.is_special as f32;
            off += 4;

            linear_layer_norm_gelu(
                &cand_in,
                off,
                self.t(16),
                self.t(17),
                self.t(18),
                self.t(19),
                &mut cand_h,
                c * D_CAND,
                D_CAND,
            );
        }

        let mut c_mean = [0.0f32; D_CAND];
        let mut top1_val = [-1e9f32; D_CAND];
        let mut top2_val = [-1e9f32; D_CAND];
        let mut top1_idx = [usize::MAX; D_CAND];
        for c in 0..c_count {
            let base = c * D_CAND;
            for d in 0..D_CAND {
                let v = cand_h[base + d];
                c_mean[d] = (f64::from(c_mean[d]) + f64::from(v)) as f32;
                if v > top1_val[d] {
                    top2_val[d] = top1_val[d];
                    top1_val[d] = v;
                    top1_idx[d] = c;
                } else if v > top2_val[d] {
                    top2_val[d] = v;
                }
            }
        }
        let inv_c = 1.0 / c_count as f64;
        for value in &mut c_mean {
            *value = (f64::from(*value) * inv_c) as f32;
        }

        let (head3_w, head3_b) = (self.t(24), self.t(25));
        let mut head_in = [0.0f32; D_CAND * 3];
        let mut head_hidden = [0.0f32; D_HEAD];
        let mut logits = vec![0.0f32; c_count];
        let mut max_logit = f64::NEG_INFINITY;
        for c in 0..c_count {
            let base = c * D_CAND;
            for d in 0..D_CAND {
                head_in[d] = cand_h[base + d];
                head_in[D_CAND + d] = if top1_idx[d] == c { top2_val[d] } else { top1_val[d] };
                head_in[2 * D_CAND + d] = c_mean[d];
            }
            linear_layer_norm_gelu(
                &head_in,
                D_CAND * 3,
                self.t(20),
                self.t(21),
                self.t(22),
                self.t(23),
                &mut head_hidden,
                0,
                D_HEAD,
            );
            let mut logit = f64::from(head3_b[0]);
            for d in 0..D_HEAD {
                logit += f64::from(head3_w[d]) * f64::from(head_hidden[d]);
            }
            logits[c] = logit as f32;
            if logit > max_logit {
                max_logit = logit;
            }
        }

        let mut probs = vec![0.0f32; c_count];
        let mut sum_exp = 0.0f64;
        for c in 0..c_count {
            let e = js::exp(f64::from(logits[c]) - max_logit);
            probs[c] = e as f32;
            sum_exp += e;
        }
        for p in &mut probs {
            *p = (f64::from(*p) / sum_exp) as f32;
        }
        probs
    }

    fn restart(&mut self, game: &TrackedGame) -> Result<(), PositionError> {
        let board = make_board(game.moves, game.start)?;
        self.known_moves = Some(game.moves.to_string());
        self.start_fen = game.start.to_string();
        let position = board.position();
        self.turn = position.turn;
        self.root = labels_of(&position.board.squares);

        let mut cands = vec![Candidate { san: None, kind: 0, is_special: 0.0, sq: Vec::new(), lbl: Vec::new() }];
        self.has_behind = false;
        if !board.history.is_empty() {
            let mut before = GameBoard::new(&board.start)?;
            for entry in &board.history[..board.history.len() - 1] {
                before.play_san(&entry.san);
            }
            let was = labels_of(&before.position().board.squares);
            let (mut sq, mut lbl) = (Vec::new(), Vec::new());
            for s in 0..NUM_SQUARES {
                if was[s] != self.root[s] {
                    sq.push(s);
                    lbl.push(was[s]);
                }
            }
            cands.push(Candidate { san: None, kind: 1, is_special: 0.0, sq, lbl });
            self.has_behind = true;
        }

        for mv in position.legal_moves() {
            let san = make_san(position, mv);
            let is_special = if san.contains('x') || san.starts_with("O-O") || san.contains('=') { 1.0 } else { 0.0 };
            let mut next = position.clone();
            next.play(mv);
            let after = labels_of(&next.board.squares);
            let (mut sq, mut lbl) = (Vec::new(), Vec::new());
            for s in 0..NUM_SQUARES {
                if after[s] != self.root[s] {
                    sq.push(s);
                    lbl.push(after[s]);
                }
            }
            cands.push(Candidate { san: Some(san), kind: 2, is_special, sq, lbl });
        }

        self.candidates = cands;
        self.done = false;
        self.streak = 0;
        self.streak_san = None;
        Ok(())
    }
}

/// Checks a frame is the right size for the trackers
#[must_use]
pub const fn is_frame(update: &[f64]) -> bool {
    update.len() == FRAME_LEN
}
