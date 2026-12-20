//! Decides which move each frame's probabilities show.
//!
//! It keeps a probability for every way the game may have gone on since the last move played: no move, any legal move, or any move and reply. Each frame shifts a little of it along
//! to the next move, then weighs each way by how well it explains the frame. Once a move's share (alone or with any
//! reply) passes the threshold it is shown provisionally, as a greedy move, and once its share with a reply does, it is
//! played for good and the tracker looks on from there. Until then a different move can replace it, such as when a
//! piece is put down and picked up again. A move whose destination the frames don't show stays split with the other
//! moves of the same piece, so it is not shown on a guess.
//!
//! The app doesn't use it on its own: `BeamTracker` runs one for each way the game may have gone, splitting where one
//! plays a move for good (see beam.rs), so a move can still be taken back.

use std::collections::HashMap;
use std::sync::Arc;

use crate::js;
use crate::labels::{EMPTY, FRAME_LEN, NUM_LABELS, labels_of};
use crate::moves::MovesPair;
use crate::position::Position;

/// How the tracker weighs the frames
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BayesianOptions {
    /// Chance that the game moves on by one more move, per `REFERENCE_INTERVAL`. Scaled to the time between frames, so
    /// the tracker behaves the same however many frames a second the device manages.
    pub move_chance: f64,
    /// How sure the tracker must be of a move before showing it, and of a move with a reply before playing it for
    /// good. Above 0.5, so only one move can pass it at a time.
    pub threshold: f64,
    /// Chance that the model read a frame with the board turned half way round, as it sometimes does in endgames.
    /// Each way is weighed by how well it explains the frame either way round. 0 reads every frame as it comes.
    pub flip_chance: f64,
}

/// Calibration temperature is baked into the model weights, so plain Bayes' rule beats hand-tuned settings
pub const DEFAULT_BAYESIAN_OPTIONS: BayesianOptions =
    BayesianOptions { move_chance: 0.01, threshold: 0.95, flip_chance: 0.05 };

/// The time between frames, in ms, that `move_chance` and frame evidence are given for: the app's 4 frames a second
pub const REFERENCE_INTERVAL: f64 = 250.0;
/// The most a frame counts for, in ms, so one frame after a stall can't carry seconds of evidence
pub const MAX_INTERVAL: f64 = 1000.0;
/// Minimum probability before taking log, for numerical safety
const LOG_FLOOR: f64 = 1e-6;

/// The game as the tracker sees it: the position it looks for moves from, and the moves and replies from there.
///
/// The pairs must be new (another Arc) for each new position, as that is how the tracker knows the game has moved on.
#[derive(Clone, Copy, Debug)]
pub struct TrackerGame<'a> {
    /// The moves and replies from `position`
    pub moves_pairs: &'a Arc<Vec<MovesPair>>,
    /// The position the tracker looks for moves from
    pub position: &'a Position,
}

/// A move to play. A greedy move is shown provisionally, until its reply confirms it; `san: None` retracts it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrackerMove {
    /// A move, in SAN, played for good
    Played(String),
    /// A move, in SAN, shown provisionally, or None to retract the one shown
    Greedy(Option<String>),
}

/// One way the game may have gone on since the last move played: a move, or a move and its reply
#[derive(Debug)]
struct Hypothesis {
    /// Its first move, as an index into firsts
    first: usize,
    /// The reply's UCI, for a pair
    second: Option<String>,
    /// For a pair, the index of the hypothesis of its first move alone
    parent: usize,
    squares: Vec<u8>,
    labels: Vec<u8>,
}

/// What a tracker works out once per position, shared by its clones
#[derive(Debug, Default)]
struct Hypotheses {
    list: Vec<Hypothesis>,
    /// The label on each square in the position the hypotheses start from
    root: Vec<u8>,
    /// Each first move's SAN
    firsts: Vec<String>,
    /// Each first move's group: the same move, but for the piece a pawn promotes to
    groups: Vec<usize>,
    group_count: usize,
    /// For each single move's hypothesis, how many replies it has
    replies: Vec<u32>,
    /// Whether each first move ends the game (checkmate or stalemate), so no reply can ever confirm it
    ends: Vec<bool>,
}

/// Follows one way the game may have gone, from the last move played
#[derive(Clone, Debug)]
pub struct BayesianTracker {
    options: BayesianOptions,
    moves_pairs: Option<Arc<Vec<MovesPair>>>,
    hypotheses: Arc<Hypotheses>,
    /// The share of no move, and of each way
    none: f64,
    belief: Vec<f64>,
    /// The move just played for good, until the game moves on to the position after it
    played: Option<String>,
    /// The move shown provisionally, if any
    shown: Option<String>,
    /// When the last frame came, in ms
    last_time: Option<f64>,
    /// How well the last frame fitted the game so far: its log-probability given the position, with every way the
    /// game may have gone on weighed by its share, scaled by the frame interval
    frame_log_likelihood: f64,
}

/// Each square's log-probability of each label in one frame
pub fn frame_logs(update: &[f64], logs: &mut [f64; FRAME_LEN]) {
    for (i, &p) in update.iter().take(FRAME_LEN).enumerate() {
        logs[i] = js::ln(js::max(p, LOG_FLOOR));
    }
}

/// log(e^a + e^b), without overflow
#[must_use]
pub fn mix(a: f64, b: f64) -> f64 {
    let top = js::max(a, b);
    if top == f64::NEG_INFINITY { top } else { top + js::ln(js::exp(a - top) + js::exp(b - top)) }
}

/// The index of the largest value, the first on a tie
fn largest(values: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..values.len() {
        if values[i] > values[best] {
            best = i;
        }
    }
    best
}

impl BayesianTracker {
    /// A tracker that starts from the position of its first frame
    #[must_use]
    pub fn new(options: BayesianOptions) -> Self {
        Self {
            options,
            moves_pairs: None,
            hypotheses: Arc::new(Hypotheses::default()),
            none: 1.0,
            belief: Vec::new(),
            played: None,
            shown: None,
            last_time: None,
            frame_log_likelihood: 0.0,
        }
    }

    /// How well the last frame fitted the game so far, as a log-probability
    #[must_use]
    pub const fn frame_log_likelihood(&self) -> f64 {
        self.frame_log_likelihood
    }

    /// Goes on as if `san` had not been played: drops every way through it, shares the rest out again, and returns
    /// the share it had, which a tracker that played it (a clone from before) takes instead
    pub fn exclude(&mut self, san: &str) -> f64 {
        let h = &self.hypotheses;
        let mut dropped = 0.0;
        for (i, hypothesis) in h.list.iter().enumerate() {
            if h.firsts[hypothesis.first] == san {
                dropped += self.belief[i];
                self.belief[i] = 0.0;
            }
        }
        let kept = 1.0 - dropped;
        if kept > 0.0 {
            self.none /= kept;
            for b in &mut self.belief {
                *b /= kept;
            }
        }
        self.played = None;
        self.shown = None;
        dropped
    }

    /// `update` is a 64x13 frame in square order, unsmoothed, and `now` the frame's time in ms
    #[expect(clippy::too_many_lines, reason = "keeps the TypeScript's update line for line")]
    pub fn update(&mut self, update: &[f64], now: f64, game: TrackerGame) -> Option<TrackerMove> {
        // The first frame counts as one at the usual rate
        let interval =
            self.last_time.map_or(REFERENCE_INTERVAL, |last| js::min(js::max(now - last, 0.0), MAX_INTERVAL));
        self.last_time = Some(now);
        let same = self.moves_pairs.as_ref().is_some_and(|pairs| Arc::ptr_eq(pairs, game.moves_pairs));
        if !same {
            self.start(&game);
        } else if self.played.is_some() {
            // The game has not moved on from the move just played yet
            return None;
        }
        let h = Arc::clone(&self.hypotheses);
        let n = h.list.len();
        let BayesianOptions { threshold, flip_chance, .. } = self.options;
        // The settings for the time since the last frame
        let steps = interval / REFERENCE_INTERVAL;
        #[expect(clippy::float_cmp, reason = "the usual interval takes move_chance as it is, as the TypeScript did")]
        let move_chance =
            if steps == 1.0 { self.options.move_chance } else { 1.0 - js::pow(1.0 - self.options.move_chance, steps) };
        let belief = &self.belief;

        // A little of each way's share moves on to the next move
        let mut next = vec![0.0f64; n];
        #[expect(clippy::cast_precision_loss, reason = "a position has a few hundred moves at most")]
        let firsts_len = h.firsts.len() as f64;
        for i in 0..n {
            let hypothesis = &h.list[i];
            if hypothesis.second.is_none() {
                let onward = if h.replies[i] > 0 { move_chance } else { 0.0 };
                next[i] = belief[i] * (1.0 - onward) + self.none * move_chance / firsts_len;
            } else {
                next[i] = belief[i] + belief[hypothesis.parent] * move_chance / f64::from(h.replies[hypothesis.parent]);
            }
        }
        let mut none = self.none * (1.0 - move_chance);

        // Each way weighed by how well it explains the frame, against the position not changing
        let mut logs = [0.0f64; FRAME_LEN];
        frame_logs(update, &mut logs);
        let root = &h.root;
        let at = |square: usize, label: u8| logs[square * NUM_LABELS + label as usize];
        // How well the position not changing explains the frame as read, and turned round (square s read as 63 - s)
        let mut upright = 0.0;
        let mut turned = 0.0;
        for square in 0..64 {
            upright += at(square, root[square]);
            if flip_chance > 0.0 {
                turned += at(63 - square, root[square]);
            }
        }
        let upright_prior = js::ln(1.0 - flip_chance);
        let turned_prior = js::ln(flip_chance);
        let unchanged = if flip_chance > 0.0 { mix(upright_prior + upright, turned_prior + turned) } else { upright };
        self.frame_log_likelihood = steps * unchanged;
        if n == 0 {
            // No legal moves: the game is over
            return None;
        }
        let mut evidence = vec![0.0f64; n];
        let mut top = 0.0f64;
        for i in 0..n {
            let Hypothesis { squares, labels, .. } = &h.list[i];
            let mut sum = 0.0;
            let mut turned_sum = 0.0;
            for k in 0..squares.len() {
                let square = squares[k] as usize;
                sum += at(square, labels[k]) - at(square, root[square]);
                turned_sum += at(63 - square, labels[k]) - at(63 - square, root[square]);
            }
            if flip_chance > 0.0 {
                sum = mix(upright_prior + upright + sum, turned_prior + turned + turned_sum) - unchanged;
            }
            evidence[i] = steps * sum;
            if evidence[i] > top {
                top = evidence[i];
            }
        }
        let mut total = none * js::exp(-top);
        for i in 0..n {
            next[i] *= js::exp(evidence[i] - top);
            total += next[i];
        }
        self.frame_log_likelihood += top + js::ln(total);
        none = none * js::exp(-top) / total;
        for value in &mut next {
            *value /= total;
        }
        self.none = none;
        self.belief = next;
        let next = &self.belief;

        // Each first move's share in all, and each group's share in all and with a reply. The threshold is above 0.5,
        // so only the largest group can pass it.
        let groups = &h.groups;
        let mut shares = vec![0.0f64; h.firsts.len()];
        let mut group_shares = vec![0.0f64; h.group_count];
        let mut replied = vec![0.0f64; h.group_count];
        for i in 0..n {
            let first = h.list[i].first;
            shares[first] += next[i];
            group_shares[groups[first]] += next[i];
            if h.list[i].second.is_some() {
                replied[groups[first]] += next[i];
            }
        }
        let best = largest(&replied);
        if replied[best] > threshold {
            let played = h.firsts[self.pick(best, &shares)].clone();
            self.played = Some(played.clone());
            self.shown = None;
            return Some(TrackerMove::Played(played));
        }
        let shown_group = largest(&group_shares);
        if group_shares[shown_group] > threshold {
            let first = self.pick(shown_group, &shares);
            let shown = h.firsts[first].clone();
            if h.ends[first] {
                // Nothing can reply to it, and the pieces moved as the board is cleared afterwards would replace it
                self.played = Some(shown.clone());
                self.shown = None;
                return Some(TrackerMove::Played(shown));
            }
            if self.shown.as_ref() != Some(&shown) {
                self.shown = Some(shown.clone());
                return Some(TrackerMove::Greedy(Some(shown)));
            }
        } else if self.shown.is_some() {
            self.shown = None;
            return Some(TrackerMove::Greedy(None));
        }
        None
    }

    /// The first move in a group with the largest share, the earliest on a tie
    fn pick(&self, group: usize, shares: &[f64]) -> usize {
        let groups = &self.hypotheses.groups;
        let mut best: Option<usize> = None;
        for first in 0..shares.len() {
            if groups[first] == group && best.is_none_or(|b| shares[first] > shares[b]) {
                best = Some(first);
            }
        }
        best.unwrap_or(0)
    }

    /// The hypotheses from a new position. After a move this tracker played, its pairs carry their share over as the
    /// reply alone, and the move itself as no move; otherwise the game starts from no move.
    fn start(&mut self, game: &TrackerGame) {
        let played = self.played.take();
        let old = Arc::clone(&self.hypotheses);
        let old_belief = std::mem::take(&mut self.belief);
        self.moves_pairs = Some(Arc::clone(game.moves_pairs));
        self.shown = None;

        let mut list: Vec<Hypothesis> = Vec::new();
        let mut firsts: Vec<String> = Vec::new();
        // The hypothesis of each first move alone, by its UCI
        let mut singles: HashMap<String, usize> = HashMap::new();
        let mut ucis: Vec<String> = Vec::new();
        for pair in game.moves_pairs.iter() {
            let uci = &pair.move1.uci;
            let m1 = &pair.move1.squares;
            if !singles.contains_key(uci) {
                singles.insert(uci.clone(), list.len());
                list.push(Hypothesis {
                    first: firsts.len(),
                    second: None,
                    parent: usize::MAX,
                    squares: m1.from.iter().chain(m1.to.iter()).copied().collect(),
                    labels: m1.from.iter().map(|_| EMPTY).chain(m1.targets.iter().copied()).collect(),
                });
                firsts.push(pair.san1.clone());
                ucis.push(uci.clone());
            }
            if let (Some(move2), Some(moves)) = (&pair.move2, &pair.moves) {
                let parent = singles[uci];
                list.push(Hypothesis {
                    first: list[parent].first,
                    second: Some(move2.uci.clone()),
                    parent,
                    squares: moves.from.iter().chain(moves.to.iter()).copied().collect(),
                    labels: moves.from.iter().map(|_| EMPTY).chain(moves.targets.iter().copied()).collect(),
                });
            }
        }
        // Promotions to each piece are generated queen first, so the queen comes first in its group. A group is the
        // UCI without the piece promoted to.
        let mut group_of: HashMap<&str, usize> = HashMap::new();
        let groups: Vec<usize> = ucis
            .iter()
            .map(|uci| {
                let key = &uci[..4];
                let size = group_of.len();
                *group_of.entry(key).or_insert(size)
            })
            .collect();
        let group_count = group_of.len();
        let mut replies = vec![0u32; list.len()];
        for hypothesis in &list {
            if hypothesis.second.is_some() {
                replies[hypothesis.parent] += 1;
            }
        }
        // Every first move has a hypothesis of its own, from the loop above
        let ends: Vec<bool> = ucis.iter().map(|uci| replies[singles[uci]] == 0).collect();
        let root = labels_of(&game.position.board.squares).to_vec();
        let mut belief = vec![0.0f64; list.len()];
        self.none = 1.0;
        if let Some(played) = played {
            let mut none = 0.0;
            for (i, h) in old.list.iter().enumerate() {
                if old.firsts[h.first] != played {
                    continue;
                }
                match &h.second {
                    None => none += old_belief[i],
                    Some(second) => {
                        if let Some(&single) = singles.get(second) {
                            belief[single] += old_belief[i];
                        }
                    }
                }
            }
            let total = none + belief.iter().fold(0.0, |a, b| a + b);
            if total > 0.0 {
                self.none = none / total;
                for b in &mut belief {
                    *b /= total;
                }
            }
        }
        self.belief = belief;
        self.hypotheses = Arc::new(Hypotheses { list, root, firsts, groups, group_count, replies, ends });
    }
}
