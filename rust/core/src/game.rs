//! A game as the app keeps it, its move times and its PGN.

use crate::START_FEN;
use crate::game_board::GameBoard;
use crate::pgn::{PgnMove, make_clock, make_outcome, write_pgn};

/// The times of the moves `after` shares with the game `before`, which `times` timed
#[must_use]
pub fn kept_times(before: &GameBoard, times: &[f64], after: &GameBoard) -> Vec<f64> {
    let kept = before.shared_moves(after).min(times.len());
    times[..kept].to_vec()
}

/// The times of the moves of `after`, given those of the game `before`.
///
/// Moves kept from before keep their times, so a move shown before it was confirmed is timed from when it was first
/// seen. New moves are timed at `elapsed`, less how long ago each was seen (`ago`, ms, by index in the game), as a move
/// the tracker corrects may have been played a few seconds before it was shown. Without `elapsed` the game is untimed.
#[must_use]
pub fn update_times(
    before: &GameBoard,
    times: &[f64],
    after: &GameBoard,
    elapsed: Option<f64>,
    ago: &[Option<f64>],
) -> Vec<f64> {
    let Some(elapsed) = elapsed else { return Vec::new() };
    let mut out = kept_times(before, times, after);
    for i in out.len()..after.history.len() {
        let ago = ago.get(i).copied().flatten().unwrap_or(0.0);
        let previous = out.last().copied().unwrap_or(0.0);
        // Never before the move before it
        out.push((elapsed - ago).max(previous));
    }
    out
}

/// Full PGN for export, with the seven standard tags plus any extra headers, and with times, the time each move took
/// as a [%emt] comment
#[must_use]
pub fn make_pgn(board: &GameBoard, times: &[f64], headers: &[(String, String)]) -> String {
    let pgn_moves: Vec<PgnMove> = board
        .history
        .iter()
        .enumerate()
        .map(|(index, entry)| PgnMove {
            san: entry.san.clone(),
            // Whole seconds, as detection is only good to about a second
            comment: times.get(index).map(|&time| {
                let previous = if index == 0 { 0.0 } else { times[index - 1] };
                format!("[%emt {}]", make_clock((time - previous) / 1000.0))
            }),
        })
        .collect();
    let mut tags: Vec<(String, String)> = [
        ("Event", "?"),
        ("Site", "?"),
        ("Date", "????.??.??"),
        ("Round", "?"),
        ("White", "?"),
        ("Black", "?"),
        ("Result", make_outcome(board.position().outcome())),
    ]
    .iter()
    .map(|&(k, v)| (k.to_string(), v.to_string()))
    .collect();
    let mut set = |key: &str, value: &str| match tags.iter_mut().find(|(k, _)| k == key) {
        // A tag set again keeps its place
        Some(entry) => entry.1 = value.to_string(),
        None => tags.push((key.to_string(), value.to_string())),
    };
    if board.start != START_FEN {
        set("SetUp", "1");
        set("FEN", &board.start);
    }
    for (key, value) in headers {
        set(key, value);
    }
    let result = tags.iter().find(|(k, _)| k == "Result").map_or_else(|| "*".to_string(), |(_, v)| v.clone());
    let start = board.start_position();
    write_pgn(&tags, &pgn_moves, start.turn, start.fullmoves, &result)
}

/// A game as the app keeps it
#[derive(Clone, Debug, PartialEq)]
pub struct Game {
    /// The position after the moves, as FEN
    pub fen: String,
    /// Numbered SAN from the start position, e.g. "1. e4 e5 2. Nf3"
    pub moves: String,
    /// The start position, as FEN
    pub start: String,
    /// The last move in UCI, or "" before any move
    pub last_move: String,
    /// Whether the last move came from outside the board (e.g. an online opponent), not from the camera
    pub from_opponent: bool,
    /// For a timed game, the ms since recording started at each move; otherwise empty
    pub times: Vec<f64>,
}

impl Game {
    /// A game with no moves
    #[must_use]
    pub fn new(start: &str) -> Self {
        Self {
            fen: start.to_string(),
            moves: String::new(),
            start: start.to_string(),
            last_move: String::new(),
            from_opponent: false,
            times: Vec::new(),
        }
    }

    /// The game a board shows, from the same start, with the times given
    #[must_use]
    pub fn from_board(board: &GameBoard, from_opponent: bool, times: Vec<f64>) -> Self {
        Self {
            fen: board.fen(),
            moves: board.moves(),
            start: board.start.clone(),
            last_move: board.last_move(),
            from_opponent,
            times,
        }
    }
}
