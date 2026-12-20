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

use crate::bayesian::{BayesianOptions, BayesianTracker, TrackerGame, TrackerMove};
use crate::game_board::{GameBoard, make_board};
use crate::js;
use crate::moves::{MovesPair, get_moves_pairs};
use crate::position::{Position, PositionError};
use crate::san::parse_san;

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

/// What a tracker shows: the whole game, and when each move was played (the `now` of the frame its tracker played it
/// on, or None for a provisional move or one from before the tracker started)
#[derive(Clone, Debug)]
pub struct TrackedMove {
    /// The whole game
    pub board: GameBoard,
    /// When each of its moves was played, in ms
    pub times: Vec<Option<f64>>,
}

/// What the tracker needs to know of the app's game
#[derive(Clone, Copy, Debug)]
pub struct TrackedGame<'a> {
    /// The start position, as FEN
    pub start: &'a str,
    /// Numbered SAN from the start position
    pub moves: &'a str,
}

/// One way the game may have gone since the moves that are final
#[derive(Clone, Debug)]
pub struct History {
    /// Moves after the final ones
    pub sans: Vec<String>,
    /// When each of `sans` was played, in ms
    pub times: Vec<f64>,
    /// The position after `sans`
    pub position: Position,
    moves_pairs: Arc<Vec<MovesPair>>,
    tracker: BayesianTracker,
    /// The log-probability of every frame given the moves, plus the log of each share taken when splitting
    pub score: f64,
    /// The move shown provisionally after `sans`, if any
    pub greedy: Option<String>,
}

/// Follows the best few histories of the game
pub struct BeamTracker {
    options: BeamOptions,
    tracker_options: BayesianOptions,
    /// The game up to the moves that are final, and the histories on from it. None until the first frame.
    start: String,
    finals: Vec<String>,
    final_times: Vec<Option<f64>>,
    histories: Option<Vec<History>>,
    /// The moves the app's game had when this tracker last checked or changed it, to see if anything else changed it
    known: Option<String>,
    /// The game last shown, as SAN with the provisional move, to show a change only once
    shown: String,
    /// Moves and replies from each position, by its key, shared between histories
    pairs: HashMap<String, Arc<Vec<MovesPair>>>,
}

impl BeamTracker {
    /// A tracker that starts from the app's game on the first frame
    #[must_use]
    pub fn new(tracker_options: BayesianOptions, options: BeamOptions) -> Self {
        Self {
            options,
            tracker_options,
            start: String::new(),
            finals: Vec::new(),
            final_times: Vec::new(),
            histories: None,
            known: None,
            shown: String::new(),
            pairs: HashMap::new(),
        }
    }

    /// The histories kept, best first
    #[must_use]
    pub fn histories(&self) -> &[History] {
        self.histories.as_deref().unwrap_or(&[])
    }

    /// `update` is a 64x13 frame in square order, `now` its time in ms, and `game` the game as it is now. Returns the
    /// game to show, if it changed.
    ///
    /// # Errors
    ///
    /// If the game's start FEN can't be read or isn't a legal position
    ///
    /// # Panics
    ///
    /// If a Bayesian tracker plays a move that isn't legal, which it never does
    pub fn update(
        &mut self,
        update: &[f64],
        now: f64,
        game: TrackedGame,
    ) -> Result<Option<TrackedMove>, PositionError> {
        let restart = self.histories.is_none() || game.start != self.start || self.known.as_deref() != Some(game.moves);
        let histories = if restart { self.restart(&game)? } else { self.histories.take().unwrap_or_default() };
        let mut next: Vec<History> = Vec::with_capacity(histories.len() * 2);
        for mut history in histories {
            let mv = history.tracker.update(
                update,
                now,
                TrackerGame { moves_pairs: &history.moves_pairs, position: &history.position },
            );
            history.score += history.tracker.frame_log_likelihood();
            match mv {
                None => next.push(history),
                Some(TrackerMove::Greedy(san)) => {
                    history.greedy = san;
                    next.push(history);
                }
                Some(TrackerMove::Played(san)) => {
                    // Split: a copy plays the move, and this history goes on without it
                    let played = history.tracker.clone();
                    let share = history.tracker.exclude(&san);
                    let mut position = history.position.clone();
                    let chess_move = parse_san(&position, &san)
                        .unwrap_or_else(|| panic!("The tracker played {san}, which is illegal here"));
                    position.play(chess_move);
                    let moves_pairs = self.moves_pairs(&position);
                    let mut sans = history.sans.clone();
                    sans.push(san);
                    let mut times = history.times.clone();
                    times.push(now);
                    next.push(History {
                        sans,
                        times,
                        position,
                        moves_pairs,
                        tracker: played,
                        score: history.score + js::ln(share),
                        greedy: None,
                    });
                    if share < 1.0 {
                        history.score += js::ln(1.0 - share);
                        history.greedy = None;
                        next.push(history);
                    }
                }
            }
        }
        let mut kept = self.prune(next);
        self.finalise(&mut kept);

        let best = &kept[0];
        let mut sans: Vec<String> = self.finals.clone();
        sans.extend(best.sans.iter().cloned());
        sans.extend(best.greedy.iter().cloned());
        let shown = sans.join(" ");
        let mut times = self.final_times.clone();
        times.extend(best.times.iter().map(|&t| Some(t)));
        if best.greedy.is_some() {
            times.push(None);
        }
        self.histories = Some(kept);
        if shown == self.shown {
            return Ok(None);
        }
        self.shown = shown;
        let mut board = GameBoard::new(&self.start)?;
        for san in &sans {
            board.play_san(san);
        }
        self.known = Some(board.moves());
        Ok(Some(TrackedMove { board, times }))
    }

    /// One history from the app's game, all of whose moves are final
    fn restart(&mut self, game: &TrackedGame) -> Result<Vec<History>, PositionError> {
        let board = make_board(game.moves, game.start)?;
        self.start = game.start.to_string();
        self.finals = board.history.iter().map(|entry| entry.san.clone()).collect();
        self.final_times = vec![None; self.finals.len()];
        self.known = Some(game.moves.to_string());
        self.shown = self.finals.join(" ");
        let position = board.position().clone();
        let moves_pairs = self.moves_pairs(&position);
        Ok(vec![History {
            sans: Vec::new(),
            times: Vec::new(),
            position,
            moves_pairs,
            tracker: BayesianTracker::new(self.tracker_options),
            score: 0.0,
            greedy: None,
        }])
    }

    /// The best histories, best first, one per position, with scores relative to the best
    fn prune(&self, mut histories: Vec<History>) -> Vec<History> {
        // Stable, as Array.prototype.sort is, so ties keep their order
        histories.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        let margin = self.options.margin;
        let top = histories[0].score;
        let mut seen: HashSet<String> = HashSet::new();
        let mut kept: Vec<History> = Vec::new();
        for history in histories {
            let key = history.position.key();
            if seen.contains(&key) || history.score < top - margin {
                continue;
            }
            seen.insert(key);
            kept.push(history);
            if kept.len() == self.options.width {
                break;
            }
        }
        let best = kept[0].score;
        for history in &mut kept {
            history.score -= best;
        }
        kept
    }

    /// Moves every history has are final
    fn finalise(&mut self, histories: &mut [History]) {
        let mut shared = 0;
        while histories.iter().all(|h| shared < h.sans.len() && h.sans[shared] == histories[0].sans[shared]) {
            shared += 1;
        }
        if shared == 0 {
            return;
        }
        self.finals.extend(histories[0].sans[..shared].iter().cloned());
        self.final_times.extend(histories[0].times[..shared].iter().map(|&t| Some(t)));
        for history in histories.iter_mut() {
            history.sans.drain(..shared);
            history.times.drain(..shared);
        }
    }

    fn moves_pairs(&mut self, position: &Position) -> Arc<Vec<MovesPair>> {
        let key = position.key();
        if let Some(pairs) = self.pairs.get(&key) {
            return Arc::clone(pairs);
        }
        if self.pairs.len() > 500 {
            self.pairs.clear();
        }
        let pairs = Arc::new(get_moves_pairs(position));
        self.pairs.insert(key, Arc::clone(&pairs));
        pairs
    }
}
