//! Follows several ways the game may have gone at once.
//!
//! A move played for good can still be taken back when later frames fit a game without it better, such as a capture and recapture that a hand over the board seemed to show.
//! Used in every mode but play, whose moves go to Lichess straight away and can't be corrected (see play.rs).
//!
//! Each history is a list of moves since the moves that are final, and a `BayesianTracker` looking on from the position
//! after them. Where a tracker would play a move for good, the history splits in two: a copy plays it, taking that
//! move's share of the tracker's belief, and the original goes on without it, taking the rest. A history's score is
//! the log-probability of every frame given its moves, plus the log of each share it took when splitting, so histories
//! with different moves can be compared. Each frame the best `width` histories are kept, and those more than `margin`
//! behind the best are dropped. Histories that reach the same position are merged, keeping the better. Moves all the
//! histories share are final.
//!
//! The game shown is the best history's, with its provisional move. When the app's game changes other than by this
//! tracker (a move taken back, a new game), it starts again from there, with every move in it final.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::bayesian::{BayesianOptions, BayesianTracker, TrackerMove};
use crate::game_board::GameBoard;
use crate::moves::{Line, lines};
use crate::position::{Move, Position, PositionKey};
use crate::san::make_san;
use crate::tracker::{MoveTracker, TrackedMove};

/// How wide the beam is
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeamOptions {
    /// How many histories to keep
    pub width: usize,
    /// How far behind the best a history may fall before it is dropped, in log-probability
    pub margin: f64,
}

/// Tuned on the 95-game validation split and verified on the 78-game held-out test split
pub const DEFAULT_BEAM_OPTIONS: BeamOptions = BeamOptions { width: 8, margin: 60.0 };

/// One way the game may have gone since the moves that are final
#[derive(Clone, Debug)]
pub struct History {
    /// Moves after the final ones
    pub moves: Vec<Move>,
    /// When each of `moves` was played, in ms
    pub times: Vec<f64>,
    /// The position after `moves`
    pub position: Position,
    tracker: BayesianTracker,
    /// The log-probability of every frame given the moves, plus the log of each share taken when splitting
    pub score: f64,
    /// The move shown provisionally after `moves`, if any
    pub greedy: Option<Move>,
}

/// Follows the best few histories of the game
pub struct BeamTracker {
    options: BeamOptions,
    tracker_options: BayesianOptions,
    /// The game up to the moves that are final
    finals: GameBoard,
    /// When each final move was played, in ms, if this tracker played it
    final_times: Vec<Option<f64>>,
    /// The ways on from the final moves, best first; none before the first restart
    histories: Vec<History>,
    /// The moves last shown, with the provisional move, to show a change only once
    shown: Vec<Move>,
    /// Moves and replies from each position, shared between histories
    lines: HashMap<PositionKey, Arc<Vec<Line>>>,
}

impl BeamTracker {
    /// A tracker that reads nothing until it is given a game with `restart`
    #[must_use]
    pub fn new(tracker_options: BayesianOptions, options: BeamOptions) -> Self {
        Self {
            options,
            tracker_options,
            finals: GameBoard::default(),
            final_times: Vec::new(),
            histories: Vec::new(),
            shown: Vec::new(),
            lines: HashMap::new(),
        }
    }

    /// The histories kept, best first
    #[must_use]
    pub fn histories(&self) -> &[History] {
        &self.histories
    }

    /// A history's moves in SAN, then its provisional move's, if any
    #[must_use]
    pub fn sans(&self, history: &History) -> (Vec<String>, Option<String>) {
        let mut position = self.finals.position().clone();
        let sans = history
            .moves
            .iter()
            .map(|&mv| {
                let san = make_san(&position, mv);
                position.play(mv);
                san
            })
            .collect();
        (sans, history.greedy.map(|mv| make_san(&position, mv)))
    }

    /// The best histories, best first, one per position, with scores relative to the best
    fn prune(&self, mut histories: Vec<History>) -> Vec<History> {
        // Stable, so ties keep their order
        histories.sort_by(|a, b| b.score.total_cmp(&a.score));
        let top = histories[0].score;
        let mut seen: HashSet<PositionKey> = HashSet::new();
        let mut kept: Vec<History> = Vec::new();
        for history in histories {
            if history.score < top - self.options.margin || !seen.insert(history.position.key()) {
                continue;
            }
            kept.push(history);
            if kept.len() == self.options.width {
                break;
            }
        }
        for history in &mut kept {
            history.score -= top;
        }
        kept
    }

    /// Moves every history has are final
    fn finalise(&mut self, histories: &mut [History]) {
        let first = &histories[0].moves;
        let shared =
            (0..first.len()).take_while(|&i| histories.iter().all(|h| h.moves.get(i) == Some(&first[i]))).count();
        if shared == 0 {
            return;
        }
        for (&mv, &time) in histories[0].moves[..shared].iter().zip(&histories[0].times) {
            self.finals.play(mv);
            self.final_times.push(Some(time));
        }
        for history in histories.iter_mut() {
            history.moves.drain(..shared);
            history.times.drain(..shared);
        }
    }

    fn lines(&mut self, position: &Position) -> Arc<Vec<Line>> {
        if self.lines.len() > 500 {
            self.lines.clear();
        }
        Arc::clone(self.lines.entry(position.key()).or_insert_with(|| Arc::new(lines(position))))
    }

    /// The history's tracker plays `mv`: a copy of the history plays it, taking that move's share, and the history
    /// goes on without it, taking the rest (if any is left)
    fn split(&mut self, mut history: History, mv: Move, now: f64, next: &mut Vec<History>) {
        let mut tracker = history.tracker.clone();
        let share = history.tracker.exclude(mv);
        let mut position = history.position.clone();
        position.play(mv);
        tracker.advance(&self.lines(&position), &position);
        let mut moves = history.moves.clone();
        moves.push(mv);
        let mut times = history.times.clone();
        times.push(now);
        next.push(History { moves, times, position, tracker, score: history.score + share.ln(), greedy: None });
        if share < 1.0 {
            history.score += (1.0 - share).ln();
            history.greedy = None;
            next.push(history);
        }
    }
}

impl MoveTracker for BeamTracker {
    /// One history from the game, all of whose moves are final
    fn restart(&mut self, game: &GameBoard) {
        let position = game.position().clone();
        let lines = self.lines(&position);
        self.finals = game.clone();
        self.final_times = vec![None; game.history.len()];
        self.shown = game.moves_played().collect();
        self.histories = vec![History {
            moves: Vec::new(),
            times: Vec::new(),
            tracker: BayesianTracker::new(self.tracker_options, &lines, &position),
            position,
            score: 0.0,
            greedy: None,
        }];
    }

    fn update(&mut self, frame: &[f64], now: f64) -> Option<TrackedMove> {
        if self.histories.is_empty() {
            return None;
        }
        let mut next: Vec<History> = Vec::with_capacity(self.histories.len() * 2);
        for mut history in std::mem::take(&mut self.histories) {
            let mv = history.tracker.update(frame, now);
            history.score += history.tracker.frame_log_likelihood();
            match mv {
                None => next.push(history),
                Some(TrackerMove::Greedy(mv)) => {
                    history.greedy = mv;
                    next.push(history);
                }
                Some(TrackerMove::Played(mv)) => self.split(history, mv, now, &mut next),
            }
        }
        let mut kept = self.prune(next);
        self.finalise(&mut kept);
        self.histories = kept;

        let best = &self.histories[0];
        let shown: Vec<Move> =
            self.finals.moves_played().chain(best.moves.iter().copied()).chain(best.greedy).collect();
        if shown == self.shown {
            return None;
        }
        self.shown = shown;
        let mut board = self.finals.clone();
        let mut times = self.final_times.clone();
        for (&mv, &time) in best.moves.iter().zip(&best.times) {
            board.play(mv);
            times.push(Some(time));
        }
        if let Some(mv) = best.greedy {
            board.play(mv);
            times.push(None);
        }
        Some(TrackedMove { board, times })
    }
}
