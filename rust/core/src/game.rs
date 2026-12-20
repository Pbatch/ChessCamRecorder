//! A game's move times and its PGN.

use crate::START_FEN;
use crate::game_board::make_board;
use crate::js;
use crate::pgn::{PgnMove, make_clock, make_outcome, write_pgn};
use crate::position::{Position, PositionError};

/// The times of the moves `after` shares with the game (`before`, timed by `times`), from the start
///
/// # Errors
///
/// If `start` isn't a legal position or a move of `before` or `after` can't be played
pub fn kept_times(start: &str, before: &str, times: &[f64], after: &str) -> Result<Vec<f64>, PositionError> {
    let before = make_board(before, start)?.history;
    let after = make_board(after, start)?.history;
    let mut kept = 0;
    while kept < before.len().min(times.len()) && after.get(kept).is_some_and(|entry| entry.san == before[kept].san) {
        kept += 1;
    }
    Ok(times[..kept].to_vec())
}

/// The times of the moves of `after`, given those of the game `before`.
///
/// Moves kept from before keep their times, so a move shown before it was confirmed is timed from when it was first
/// seen. New moves are timed at `elapsed`, less how long ago each was seen (`ago`, ms, by index in the game, NaN for
/// none), as a move the tracker corrects may have been played a few seconds before it was shown, and without
/// `elapsed` the game is untimed.
///
/// # Errors
///
/// If `start` isn't a legal position or a move of `before` or `after` can't be played
pub fn update_times(
    start: &str,
    before: &str,
    times: &[f64],
    after: &str,
    elapsed: Option<f64>,
    ago: &[f64],
) -> Result<Vec<f64>, PositionError> {
    let Some(elapsed) = elapsed else { return Ok(Vec::new()) };
    let mut out = kept_times(start, before, times, after)?;
    let count = make_board(after, start)?.history.len();
    for i in out.len()..count {
        let ago_i = ago.get(i).copied().filter(|a| !a.is_nan()).unwrap_or(0.0);
        let previous = if i == 0 { 0.0 } else { out.get(i - 1).copied().unwrap_or(0.0) };
        // Never before the move before it
        out.push(js::max(elapsed - ago_i, previous));
    }
    Ok(out)
}

/// Full PGN for export, with the seven standard tags plus any extra headers, and with times, the time each move took
/// as a [%emt] comment
///
/// # Errors
///
/// If `start` isn't a legal position or a move can't be played
pub fn make_pgn(
    start: &str,
    moves: &str,
    times: &[f64],
    headers: &[(String, String)],
) -> Result<String, PositionError> {
    let board = make_board(moves, start)?;
    let pgn_moves: Vec<PgnMove> = board
        .history
        .iter()
        .enumerate()
        .map(|(index, entry)| PgnMove {
            san: entry.san.clone(),
            // Whole seconds, as detection is only good to about a second
            comment: (index < times.len()).then(|| {
                let previous = if index == 0 { 0.0 } else { times[index - 1] };
                format!("[%emt {}]", make_clock((times[index] - previous) / 1000.0))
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
        // A Map keeps a key where it was first set
        Some(entry) => entry.1 = value.to_string(),
        None => tags.push((key.to_string(), value.to_string())),
    };
    if start != START_FEN {
        set("SetUp", "1");
        set("FEN", start);
    }
    for (key, value) in headers {
        set(key, value);
    }
    let result = tags.iter().find(|(k, _)| k == "Result").map_or_else(|| "*".to_string(), |(_, v)| v.clone());
    let start_position = Position::from_fen(start)?;
    Ok(write_pgn(&tags, &pgn_moves, start_position.turn, start_position.fullmoves, &result))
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
    pub fn from_board(board: &crate::GameBoard, from_opponent: bool, times: Vec<f64>) -> Self {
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
