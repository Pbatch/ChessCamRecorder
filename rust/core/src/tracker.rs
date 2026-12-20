//! What reads moves off the board frame by frame: `BeamTracker`, or `PlayTracker` in play mode.

use crate::board::Color;
use crate::game_board::GameBoard;

/// What a tracker shows: the whole game, and when each move was played (the `now` of the frame it was played on, or
/// None for a provisional move or one from before the tracker started)
#[derive(Clone, Debug)]
pub struct TrackedMove {
    /// The whole game
    pub board: GameBoard,
    /// When each of its moves was played, in ms
    pub times: Vec<Option<f64>>,
}

/// Reads moves off the board, frame by frame
pub trait MoveTracker: Send {
    /// Follows `game` from now on, with all its moves final: when the game changes other than by this tracker, such as
    /// a move taken back, a new game or the online opponent's move
    fn restart(&mut self, game: &GameBoard);

    /// `frame` is a 64x13 state in square order, and `now` its time in ms. Returns the game to show, if it changed.
    fn update(&mut self, frame: &[f64], now: f64) -> Option<TrackedMove>;

    /// The side the user plays, for a tracker that reads only that side's moves; None for whichever side is to move
    fn set_color(&mut self, _color: Option<Color>) {}
}
