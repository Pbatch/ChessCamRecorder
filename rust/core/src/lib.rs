//! ChessCam's move tracking and chess rules: everything @chesscam/recorder does between the model's outputs and the
//! game, without the browser. The web package runs it as WebAssembly (rust/wasm); native apps can link it directly.
//!
//! Moves are `Move` values throughout; SAN and FEN are only read and written at the edges, and by `GameBoard` for
//! display.

pub mod autocrop;
pub mod bayesian;
pub mod beam;
pub mod board;
pub mod fit;
pub mod game;
pub mod game_board;
pub mod labels;
pub mod model;
pub mod moves;
pub mod pgn;
pub mod play;
pub mod position;
pub mod read;
pub mod san;
pub mod session;
pub mod tracker;

pub use board::{Board, Color, Role, Square};
pub use game_board::GameBoard;
pub use position::{FenError, IllegalSetup, Move, Outcome, Position, PositionError, PositionKey, Setup};

/// The standard start position
pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
