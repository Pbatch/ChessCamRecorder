//! Play mode's move tracker: a small learned network (`SymmetricSquareScorer` with the frame interval, 5,357
//! parameters).
//!
//! A GRU cell per square and label runs across the frames. Each frame, every legal move is scored from the cells of
//! the squares it changes, against the rest of the board and the other moves, and the move is played once its
//! probability passes `tau`.
#![expect(clippy::cast_possible_truncation, reason = "activations are stored as f32 and summed in f64")]
#![expect(clippy::cast_precision_loss, reason = "counts of squares and moves are small")]

use std::fmt;

use crate::board::{Color, Role};
use crate::game_board::GameBoard;
use crate::labels::{EMPTY, NUM_LABELS, labels_of};
use crate::position::{Move, Position};
use crate::tracker::{MoveTracker, TrackedMove};

const NUM_SQUARES: usize = 64;
const EPS: f64 = 1e-6;
const LN_EPS: f64 = 1e-5;
const D_CELL: usize = 8;
const D_SQ: usize = 16;
const D_OTHER: usize = 4;
const D_CHG: usize = 24;
const D_CAND: usize = 32;
const D_HEAD: usize = 16;
/// A change's input: the cells of its label and the root label, then 6 numbers
const CHG_IN: usize = 2 * D_CELL + 6;
/// A candidate's input: its changes' mean and min, the other squares' mean and max, and 4 numbers
const CAND_IN: usize = 2 * D_CHG + D_SQ + D_OTHER + 4;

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

/// The tracker's network, as exported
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

/// Weights that don't fit the network: a tensor is missing or the wrong size
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightsError(pub String);

impl fmt::Display for WeightsError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "The play weights don't fit the network: {}", self.0)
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

/// Takes the tensors in order, checking each one's size
struct Tensors<'a> {
    tensors: std::slice::Iter<'a, Vec<f32>>,
    names: std::slice::Iter<'static, &'static str>,
}

impl Tensors<'_> {
    fn take(&mut self, size: usize) -> Result<Vec<f32>, WeightsError> {
        let name = self.names.next().copied().unwrap_or("?");
        match self.tensors.next() {
            Some(tensor) if tensor.len() == size => Ok(tensor.clone()),
            Some(tensor) => Err(WeightsError(format!("{name} has {} values, not {size}", tensor.len()))),
            None => Err(WeightsError(format!("{name} is missing"))),
        }
    }
}

/// A fully connected layer
struct Linear {
    weight: Vec<f32>,
    bias: Vec<f32>,
    in_dim: usize,
}

impl Linear {
    fn new(tensors: &mut Tensors, in_dim: usize, out_dim: usize) -> Result<Self, WeightsError> {
        Ok(Self { weight: tensors.take(out_dim * in_dim)?, bias: tensors.take(out_dim)?, in_dim })
    }

    /// The output `o` for an input
    fn output(&self, o: usize, input: &[f32]) -> f64 {
        let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
        f64::from(self.bias[o]) + row.iter().zip(input).map(|(&w, &x)| f64::from(w) * f64::from(x)).sum::<f64>()
    }

    fn apply(&self, input: &[f32], out: &mut [f32]) {
        for (o, value) in out.iter_mut().enumerate() {
            *value = self.output(o, input) as f32;
        }
    }
}

/// A linear layer, then `LayerNorm`, then GELU
struct Block {
    linear: Linear,
    norm_weight: Vec<f32>,
    norm_bias: Vec<f32>,
}

impl Block {
    fn new(tensors: &mut Tensors, in_dim: usize, out_dim: usize) -> Result<Self, WeightsError> {
        Ok(Self {
            linear: Linear::new(tensors, in_dim, out_dim)?,
            norm_weight: tensors.take(out_dim)?,
            norm_bias: tensors.take(out_dim)?,
        })
    }

    fn apply(&self, input: &[f32], out: &mut [f32]) {
        self.linear.apply(input, out);
        let n = out.len() as f64;
        let mean = out.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let variance = out.iter().map(|&x| (f64::from(x) - mean).powi(2)).sum::<f64>() / n;
        let inv_std = 1.0 / (variance + LN_EPS).sqrt();
        for (o, value) in out.iter_mut().enumerate() {
            let normed =
                (f64::from(*value) - mean) * inv_std * f64::from(self.norm_weight[o]) + f64::from(self.norm_bias[o]);
            *value = gelu(normed) as f32;
        }
    }
}

/// A GRU cell, as `PyTorch` has it
struct Gru {
    input: Linear,
    hidden: Linear,
}

impl Gru {
    /// Moves the state `h` on by an input
    fn step(&self, x: &[f32], h: &mut [f32]) {
        let mut gi = [0.0f32; 3 * D_CELL];
        let mut gh = [0.0f32; 3 * D_CELL];
        self.input.apply(x, &mut gi);
        self.hidden.apply(h, &mut gh);
        for d in 0..D_CELL {
            let reset = sigmoid(f64::from(gi[d]) + f64::from(gh[d]));
            let update = sigmoid(f64::from(gi[D_CELL + d]) + f64::from(gh[D_CELL + d]));
            let new = (f64::from(gi[2 * D_CELL + d]) + reset * f64::from(gh[2 * D_CELL + d])).tanh();
            h[d] = ((1.0 - update) * new + update * f64::from(h[d])) as f32;
        }
    }
}

/// The network's layers
struct Network {
    use_dt: bool,
    /// A cell's input from its square and label's probability (and the frame interval), into the GRU
    cell_in: Linear,
    cell: Gru,
    /// A square's state, from its root label's cell and probabilities
    square: Block,
    /// What a square contributes to the other squares' max
    other: Linear,
    /// One square a move changes
    change: Block,
    /// A move, from its changes and the rest of the board
    candidate: Block,
    /// A move's logit, against the other moves
    head: Block,
    head_out: Linear,
}

impl Network {
    fn new(weights: &PlayWeights) -> Result<Self, WeightsError> {
        let tensors = &mut Tensors { tensors: weights.tensors.iter(), names: TENSOR_NAMES.iter() };
        let cell_inputs = if weights.use_dt { 3 } else { 2 };
        let cell_in = Linear::new(tensors, cell_inputs, D_CELL)?;
        let (input_weight, hidden_weight) = (tensors.take(3 * D_CELL * D_CELL)?, tensors.take(3 * D_CELL * D_CELL)?);
        let (input_bias, hidden_bias) = (tensors.take(3 * D_CELL)?, tensors.take(3 * D_CELL)?);
        let cell = Gru {
            input: Linear { weight: input_weight, bias: input_bias, in_dim: D_CELL },
            hidden: Linear { weight: hidden_weight, bias: hidden_bias, in_dim: D_CELL },
        };
        let network = Self {
            use_dt: weights.use_dt,
            cell_in,
            cell,
            square: Block::new(tensors, D_CELL + 3, D_SQ)?,
            other: Linear::new(tensors, D_SQ, D_OTHER)?,
            change: Block::new(tensors, CHG_IN, D_CHG)?,
            candidate: Block::new(tensors, CAND_IN, D_CAND)?,
            head: Block::new(tensors, 3 * D_CAND, D_HEAD)?,
            head_out: Linear::new(tensors, D_HEAD, 1)?,
        };
        if tensors.tensors.next().is_some() {
            return Err(WeightsError("there are more tensors than the network has".to_string()));
        }
        Ok(network)
    }
}

/// What a candidate is: the board as it stands, the last move taken back, or a legal move
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Stay = 0,
    Behind = 1,
    Move = 2,
}

struct Candidate {
    kind: Kind,
    /// The move, for a legal move
    mv: Option<Move>,
    /// A capture, castling or a promotion
    special: bool,
    /// The squares it changes, and the label each ends with
    squares: Vec<usize>,
    labels: Vec<u8>,
}

impl Candidate {
    /// The board going from `root` to `labels`
    fn new(kind: Kind, mv: Option<Move>, special: bool, root: &[u8; 64], labels: &[u8; 64]) -> Self {
        let squares: Vec<usize> = (0..NUM_SQUARES).filter(|&s| labels[s] != root[s]).collect();
        let labels = squares.iter().map(|&s| labels[s]).collect();
        Self { kind, mv, special, squares, labels }
    }
}

/// Whether a move captures, castles or promotes
fn is_special(position: &Position, mv: Move) -> bool {
    let role = position.board.get(mv.from).map(|piece| piece.role);
    let castles = role == Some(Role::King) && mv.from.file().abs_diff(mv.to.file()) == 2;
    let en_passant = role == Some(Role::Pawn) && Some(mv.to) == position.ep_square;
    position.board.get(mv.to).is_some() || en_passant || castles || mv.promotion.is_some()
}

// Abramowitz & Stegun 7.1.26 erf approximation (max error ~1.5e-7)
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0
        - ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592)
            * t
            * (-x * x).exp();
    y.copysign(x)
}

fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2))
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn log_eps(p: f64) -> f64 {
    p.max(EPS).ln()
}

/// Plays the user's move once it is certain, for play mode
pub struct PlayTracker {
    network: Network,
    color: Option<Color>,
    tau: f64,
    hold: u32,

    /// Each square and label's GRU state
    cells: Vec<f32>,
    last_time: Option<f64>,

    /// The game it follows
    game: GameBoard,
    /// The label on each square in the game's position
    root: [u8; 64],
    candidates: Vec<Candidate>,
    /// Whether it has played its move in this position
    done: bool,
    /// The move it has been sure of, and for how many frames in a row
    streak: u32,
    streak_move: Option<Move>,
}

impl PlayTracker {
    /// A tracker that reads nothing until it is given a game with `restart`
    ///
    /// # Errors
    ///
    /// If the weights don't fit the network
    pub fn new(weights: &PlayWeights, options: PlayOptions) -> Result<Self, WeightsError> {
        Ok(Self {
            network: Network::new(weights)?,
            color: options.color,
            tau: options.tau,
            hold: options.hold,
            cells: vec![0.0; NUM_SQUARES * NUM_LABELS * D_CELL],
            last_time: None,
            game: GameBoard::default(),
            root: [EMPTY; 64],
            candidates: Vec::new(),
            done: true,
            streak: 0,
            streak_move: None,
        })
    }

    /// Forgets every frame, and looks for a move in the game afresh
    pub fn reset(&mut self) {
        self.cells.fill(0.0);
        self.last_time = None;
        let game = self.game.clone();
        self.restart(&game);
    }

    const fn end_streak(&mut self) {
        self.streak = 0;
        self.streak_move = None;
    }

    fn step_cells(&mut self, frame: &[f64], dt: f64) {
        let network = &self.network;
        let mut x = [0.0f32; D_CELL];
        for (i, cell) in self.cells.as_chunks_mut::<D_CELL>().0.iter_mut().enumerate() {
            let p = frame[i];
            let input = [p as f32, log_eps(p) as f32, dt as f32];
            let input = if network.use_dt { &input[..] } else { &input[..2] };
            for (d, value) in x.iter_mut().enumerate() {
                *value = gelu(network.cell_in.output(d, input)) as f32;
            }
            network.cell.step(&x, cell);
        }
    }

    /// Each candidate's probability
    fn score_candidates(&self, frame: &[f64]) -> Vec<f32> {
        let network = &self.network;
        let root = &self.root;
        let p = |square: usize, label: usize| frame[square * NUM_LABELS + label];
        let cell = |square: usize, label: usize| {
            let at = (square * NUM_LABELS + label) * D_CELL;
            &self.cells[at..at + D_CELL]
        };

        // Each square's state, and what it shows the other squares
        let mut square_state = vec![[0.0f32; D_SQ]; NUM_SQUARES];
        let mut square_sum = [0.0f64; D_SQ];
        let mut other = vec![[0.0f32; D_OTHER]; NUM_SQUARES];
        for square in 0..NUM_SQUARES {
            let entropy = -(0..NUM_LABELS).map(|label| p(square, label) * log_eps(p(square, label))).sum::<f64>();
            let root_label = root[square] as usize;
            let p_root = p(square, root_label);
            let mut input = [0.0f32; D_CELL + 3];
            input[..D_CELL].copy_from_slice(cell(square, root_label));
            input[D_CELL..].copy_from_slice(&[p_root as f32, log_eps(p_root) as f32, entropy as f32]);
            network.square.apply(&input, &mut square_state[square]);
            for (sum, &x) in square_sum.iter_mut().zip(&square_state[square]) {
                *sum += f64::from(x);
            }
            network.other.apply(&square_state[square], &mut other[square]);
        }

        // Each candidate, from the squares it changes and the rest of the board
        let mut hidden = vec![[0.0f32; D_CAND]; self.candidates.len()];
        for (candidate, out) in self.candidates.iter().zip(&mut hidden) {
            let m = candidate.squares.len();
            let mut change_mean = [0.0f64; D_CHG];
            let mut change_min = [if m > 0 { f32::MAX } else { 0.0 }; D_CHG];
            let mut changed_sum = [0.0f64; D_SQ];
            for (&square, &label) in candidate.squares.iter().zip(&candidate.labels) {
                let (label, root_label) = (label as usize, root[square] as usize);
                let (p_after, p_root) = (p(square, label), p(square, root_label));
                let (lp_after, lp_root) = (log_eps(p_after), log_eps(p_root));
                let mut input = [0.0f32; CHG_IN];
                input[..D_CELL].copy_from_slice(cell(square, label));
                input[D_CELL..2 * D_CELL].copy_from_slice(cell(square, root_label));
                input[2 * D_CELL..].copy_from_slice(&[
                    p_after as f32,
                    lp_after as f32,
                    p_root as f32,
                    lp_root as f32,
                    (lp_after - lp_root) as f32,
                    if label == usize::from(EMPTY) { 1.0 } else { 0.0 },
                ]);
                let mut change = [0.0f32; D_CHG];
                network.change.apply(&input, &mut change);
                for d in 0..D_CHG {
                    change_mean[d] += f64::from(change[d]) / m as f64;
                    change_min[d] = change_min[d].min(change[d]);
                }
                for (sum, &x) in changed_sum.iter_mut().zip(&square_state[square]) {
                    *sum += f64::from(x);
                }
            }
            let rest = ((NUM_SQUARES - m) as f64).max(1.0);
            let mut input = Vec::with_capacity(CAND_IN);
            input.extend(change_mean.iter().map(|&x| x as f32));
            input.extend(change_min);
            input.extend(square_sum.iter().zip(&changed_sum).map(|(&all, &changed)| ((all - changed) / rest) as f32));
            input.extend((0..D_OTHER).map(|o| {
                (0..NUM_SQUARES)
                    .filter(|square| !candidate.squares.contains(square))
                    .map(|square| other[square][o])
                    .fold(-1e9f32, f32::max)
            }));
            input.extend(
                [Kind::Stay, Kind::Behind, Kind::Move].map(|kind| if candidate.kind == kind { 1.0 } else { 0.0 }),
            );
            input.push(if candidate.special { 1.0 } else { 0.0 });
            network.candidate.apply(&input, out);
        }

        self.probabilities(&hidden)
    }

    /// Each candidate's probability, from its hidden state against the best of the others' and their mean
    fn probabilities(&self, hidden: &[[f32; D_CAND]]) -> Vec<f32> {
        let network = &self.network;
        let count = hidden.len();
        let mut mean = [0.0f32; D_CAND];
        let mut best = [(-1e9f32, usize::MAX); D_CAND];
        let mut second = [-1e9f32; D_CAND];
        for (c, h) in hidden.iter().enumerate() {
            for d in 0..D_CAND {
                mean[d] += h[d] / count as f32;
                if h[d] > best[d].0 {
                    second[d] = best[d].0;
                    best[d] = (h[d], c);
                } else if h[d] > second[d] {
                    second[d] = h[d];
                }
            }
        }
        let logits: Vec<f64> = hidden
            .iter()
            .enumerate()
            .map(|(c, h)| {
                let mut input = [0.0f32; 3 * D_CAND];
                for d in 0..D_CAND {
                    input[d] = h[d];
                    input[D_CAND + d] = if best[d].1 == c { second[d] } else { best[d].0 };
                    input[2 * D_CAND + d] = mean[d];
                }
                let mut head = [0.0f32; D_HEAD];
                network.head.apply(&input, &mut head);
                network.head_out.output(0, &head)
            })
            .collect();

        let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|&logit| (logit - top).exp()).collect();
        let total: f64 = exps.iter().sum();
        exps.iter().map(|&e| (e / total) as f32).collect()
    }
}

impl MoveTracker for PlayTracker {
    fn restart(&mut self, game: &GameBoard) {
        self.game = game.clone();
        let position = game.position();
        self.root = labels_of(&position.board);
        let mut candidates = vec![Candidate::new(Kind::Stay, None, false, &self.root, &self.root)];
        if !game.history.is_empty() {
            let mut before = game.clone();
            before.undo();
            let labels = labels_of(&before.position().board);
            candidates.push(Candidate::new(Kind::Behind, None, false, &self.root, &labels));
        }
        for mv in position.legal_moves() {
            let mut next = position.clone();
            next.play(mv);
            let labels = labels_of(&next.board);
            candidates.push(Candidate::new(Kind::Move, Some(mv), is_special(position, mv), &self.root, &labels));
        }
        self.candidates = candidates;
        self.done = false;
        self.end_streak();
    }

    fn update(&mut self, frame: &[f64], now: f64) -> Option<TrackedMove> {
        if let Some(last) = self.last_time {
            self.step_cells(frame, ((now - last) / 1000.0).clamp(0.0, 2.0));
        } else {
            // Warms the cells up from zero to the board's resting state
            for _ in 0..16 {
                self.step_cells(frame, 0.25);
            }
        }
        self.last_time = Some(now);

        let waiting = self.done || self.color.is_some_and(|color| self.game.position().turn != color);
        let Some(first_move) = self.candidates.iter().position(|c| c.kind == Kind::Move).filter(|_| !waiting) else {
            self.end_streak();
            return None;
        };
        let probs = self.score_candidates(frame);
        let mut best = first_move;
        for i in first_move + 1..probs.len() {
            if probs[i] > probs[best] {
                best = i;
            }
        }
        let mv = self.candidates[best].mv.filter(|_| f64::from(probs[best]) >= self.tau);
        let Some(mv) = mv else {
            self.end_streak();
            return None;
        };
        self.streak = if self.streak_move == Some(mv) { self.streak + 1 } else { 1 };
        self.streak_move = Some(mv);
        if self.streak <= self.hold {
            return None;
        }
        self.end_streak();
        self.done = true;

        let mut times: Vec<Option<f64>> = vec![None; self.game.history.len()];
        times.push(Some(now));
        self.game.play(mv);
        Some(TrackedMove { board: self.game.clone(), times })
    }

    fn set_color(&mut self, color: Option<Color>) {
        self.color = color;
    }
}
