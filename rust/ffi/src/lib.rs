//! Kotlin and Swift bindings of chesscam-core, through UniFFI.
//!
//! A native app's recorder drives a `Session` as
//! src/recorder.ts does in the browser (see `chesscam_core::session`), and keeps its game with `GameBoard`, `make_pgn`
//! and the rest. Generate the bindings with scripts/build-ffi.sh.
#![expect(clippy::needless_pass_by_value, reason = "UniFFI passes exported functions their arguments by value")]

use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use chesscam_core::board::Color as CoreColor;
use chesscam_core::fit::{BoardFit as CoreFit, Roi as CoreRoi};
use chesscam_core::game::{Game as CoreGame, make_pgn as core_make_pgn};
use chesscam_core::pgn::make_outcome;
use chesscam_core::position::PositionError;
use chesscam_core::san::make_uci;
use chesscam_core::session;

uniffi::setup_scaffolding!();

/// Why a call failed
#[derive(Debug, uniffi::Error)]
pub enum ChessError {
    /// A FEN that can't be read
    Fen {
        /// The FEN
        fen: String,
    },
    /// A position the rules don't allow: empty, kings, opposite-check or pawns-on-backrank
    Illegal {
        /// Which rule it breaks
        reason: String,
    },
}

impl fmt::Display for ChessError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Fen { fen } => write!(f, "Invalid FEN: {fen}"),
            Self::Illegal { reason } => write!(f, "Illegal position: {reason}"),
        }
    }
}

impl std::error::Error for ChessError {}

impl From<PositionError> for ChessError {
    fn from(error: PositionError) -> Self {
        match error {
            PositionError::Fen(fen) => Self::Fen { fen: fen.0 },
            PositionError::Illegal(reason) => Self::Illegal { reason: reason.name().to_string() },
        }
    }
}

/// A side
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum Color {
    /// White
    White,
    /// Black
    Black,
}

impl From<Color> for CoreColor {
    fn from(color: Color) -> Self {
        match color {
            Color::White => Self::White,
            Color::Black => Self::Black,
        }
    }
}

/// A region of the video, in video pixels
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct Roi {
    /// The left edge
    pub x: f64,
    /// The top edge
    pub y: f64,
    /// The width
    pub width: f64,
    /// The height
    pub height: f64,
}

impl From<Roi> for CoreRoi {
    fn from(roi: Roi) -> Self {
        Self { x: roi.x, y: roi.y, width: roi.width, height: roi.height }
    }
}

impl From<CoreRoi> for Roi {
    fn from(roi: CoreRoi) -> Self {
        Self { x: roi.x, y: roi.y, width: roi.width, height: roi.height }
    }
}

/// A point or a direction in the video, in video pixels
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct Point {
    /// Rightwards
    pub x: f64,
    /// Downwards
    pub y: f64,
}

/// The board fitted to the model's square positions
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct BoardFit {
    /// The board's outer corners in video pixels: a8, h8, h1, a1
    pub corners: Vec<Point>,
    /// Squares whose position agrees with the fit, of 64
    pub inliers: u32,
    /// How sure the model is of where the squares are: their median sigma, in squares of the fitted board
    pub sigma: f64,
}

impl From<CoreFit> for BoardFit {
    fn from(fit: CoreFit) -> Self {
        Self {
            corners: fit.corners.iter().map(|&[x, y]| Point { x, y }).collect(),
            inliers: fit.inliers,
            sigma: fit.sigma,
        }
    }
}

impl From<&BoardFit> for CoreFit {
    fn from(fit: &BoardFit) -> Self {
        let corner = |i: usize| fit.corners.get(i).map_or([f64::NAN; 2], |p| [p.x, p.y]);
        Self { corners: [corner(0), corner(1), corner(2), corner(3)], inliers: fit.inliers, sigma: fit.sigma }
    }
}

/// One frame's reading
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct Detection {
    /// A 64x13 state in square order (a1..h8)
    pub update: Vec<f64>,
    /// The direction of rank 8 in video pixels, if the model gives it
    pub direction: Option<Point>,
    /// The board fitted to the squares' positions, if the model gives them and a board could be fitted
    pub fit: Option<BoardFit>,
}

impl From<&Detection> for session::Detection {
    fn from(detection: &Detection) -> Self {
        Self {
            update: detection.update.clone(),
            direction: detection.direction.map(|p| [p.x, p.y]),
            fit: detection.fit.as_ref().map(CoreFit::from),
        }
    }
}

/// The reading from the model's outputs for a read of `rect` of the video (the whole frame when no region was read).
///
/// The outputs are the 64x13 probabilities, and if the model gives them, where each square query looked (64x2) and each square's
/// position (64x3), all in FEN order (a8..h1)
#[uniffi::export]
pub fn detection_from_outputs(
    probs: Vec<f32>,
    centroids: Option<Vec<f32>>,
    positions: Option<Vec<f32>>,
    rect: Roi,
) -> Detection {
    let detection = session::Detection::from_outputs(&probs, centroids.as_deref(), positions.as_deref(), rect.into());
    Detection {
        update: detection.update,
        direction: detection.direction.map(|[x, y]| Point { x, y }),
        fit: detection.fit.map(BoardFit::from),
    }
}

/// A game as the app keeps it
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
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

impl From<CoreGame> for Game {
    fn from(game: CoreGame) -> Self {
        Self {
            fen: game.fen,
            moves: game.moves,
            start: game.start,
            last_move: game.last_move,
            from_opponent: game.from_opponent,
            times: game.times,
        }
    }
}

/// The standard start position
#[uniffi::export]
#[must_use]
pub fn start_fen() -> String {
    chesscam_core::START_FEN.to_string()
}

/// A game with no moves
#[uniffi::export]
#[must_use]
pub fn new_game(start: String) -> Game {
    CoreGame::new(&start).into()
}

/// A PGN tag, in the order given
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct Header {
    /// The tag's name, e.g. "White"
    pub key: String,
    /// Its value
    pub value: String,
}

fn headers_of(headers: Vec<Header>) -> Vec<(String, String)> {
    headers.into_iter().map(|h| (h.key, h.value)).collect()
}

/// Full PGN for export, with the seven standard tags plus any extra headers, and with each move's time as [%emt]
///
/// # Errors
///
/// If the game's start FEN can't be read or isn't a legal position
#[uniffi::export]
pub fn make_pgn(game: Game, headers: Vec<Header>) -> Result<String, ChessError> {
    Ok(core_make_pgn(&game.start, &game.moves, &game.times, &headers_of(headers))?)
}

/// How a session reads the board
#[derive(Clone, Debug, uniffi::Record)]
pub struct SessionOptions {
    /// The start position as FEN
    #[uniffi(default = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")]
    pub start: String,
    /// Whether to time each move, for [%emt] in the PGN
    #[uniffi(default = true)]
    pub timed: bool,
    /// Play mode: only the user's move is read, once it is certain; the opponent's come with `set_game`
    #[uniffi(default = false)]
    pub play: bool,
    /// The side the user plays in play mode, or none for whichever side is to move
    #[uniffi(default = None)]
    pub color: Option<Color>,
    /// Whether the model gives the squares' positions, so the session can find the board itself
    #[uniffi(default = true)]
    pub locates: bool,
    /// The board's region of the video, or none to find it (with a model that locates)
    #[uniffi(default = None)]
    pub roi: Option<Roi>,
}

/// The moves to set, e.g. after a takeback, a new game or a move from an online opponent
#[derive(Clone, Debug, uniffi::Record)]
pub struct GameChange {
    /// Numbered SAN from the start position
    pub moves: String,
    /// The start position, by default the game's
    #[uniffi(default = None)]
    pub start: Option<String>,
    /// Whether the last move is the online opponent's
    #[uniffi(default = false)]
    pub from_opponent: bool,
    /// The times to keep, if timed; by default the times of the moves the game still has
    #[uniffi(default = None)]
    pub times: Option<Vec<f64>>,
}

/// Something for the app to show
#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum Event {
    /// The game changed. A later update may take back or replace recent moves, as the tracker corrects a misread.
    Update {
        /// The game now
        game: Game,
    },
    /// The region the session cropped to itself changed: none while it looks for the board in the whole frame
    Crop {
        /// The region now
        roi: Option<Roi>,
    },
    /// The board's corners, clockwise from the region's top left, when the board turns
    Orientation {
        /// Their square names, e.g. "a8"
        corners: Vec<String>,
    },
}

fn events_of(events: Vec<session::Event>) -> Vec<Event> {
    events
        .into_iter()
        .map(|event| match event {
            session::Event::Update(game) => Event::Update { game: game.into() },
            session::Event::Roi(roi) => Event::Crop { roi: roi.map(Roi::from) },
            session::Event::Orientation(corners) => {
                Event::Orientation { corners: corners.iter().map(std::string::ToString::to_string).collect() }
            }
        })
        .collect()
}

/// What became of a read
#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum Step {
    /// Dropped: it was read before the board was looked for afresh, or while paused
    Ignored,
    /// Read the same frame again in this region, and pass that read to `on_reread` instead
    ReadAgain {
        /// The region to read
        roi: Roi,
    },
    /// Dropped: the model gave a probability that isn't finite
    NonFinite,
    /// Taken, with what to show, in order
    Read {
        /// The events
        events: Vec<Event>,
    },
}

impl From<session::Step> for Step {
    fn from(step: session::Step) -> Self {
        match step {
            session::Step::Ignored => Self::Ignored,
            session::Step::ReadAgain(roi) => Self::ReadAgain { roi: roi.into() },
            session::Step::NonFinite => Self::NonFinite,
            session::Step::Read(events) => Self::Read { events: events_of(events) },
        }
    }
}

/// The recorder's per-frame logic.
///
/// The app runs the loop: it calls tick often, and when a frame is due it notes
/// `epoch()`, reads `crop()` of the frame with the model (the whole frame when none), and passes the read to `on_read`,
/// which may ask for the frame to be read again in a region, for `on_reread`. Safe to share between threads.
#[derive(uniffi::Object)]
pub struct Session(Mutex<session::Session>);

impl Session {
    fn lock(&self) -> MutexGuard<'_, session::Session> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[uniffi::export]
impl Session {
    /// A session, paused: call `start()`
    ///
    /// # Errors
    ///
    /// If the start FEN can't be read or isn't a legal position
    #[uniffi::constructor]
    pub fn new(options: SessionOptions) -> Result<Arc<Self>, ChessError> {
        let options = session::SessionOptions {
            start: options.start,
            timed: options.timed,
            play: options.play,
            color: options.color.map(CoreColor::from),
            locates: options.locates,
            roi: options.roi.map(CoreRoi::from),
        };
        Ok(Arc::new(Self(Mutex::new(session::Session::new(&options)?))))
    }

    /// The game so far
    pub fn game(&self) -> Game {
        self.lock().game().clone().into()
    }

    /// Whether it is reading the board, rather than paused
    pub fn playing(&self) -> bool {
        self.lock().playing()
    }

    /// The play clock, in ms: it stops while paused
    pub fn clock(&self) -> f64 {
        self.lock().clock()
    }

    /// Starts or resumes reading the board. A pause counts as no time at all, for move times or for corrections.
    pub fn start(&self) {
        self.lock().start();
    }

    /// Stops reading the board until `start()`
    pub fn pause(&self) {
        self.lock().pause();
    }

    /// Moves the play clock on to `now` (ms, any monotonic clock), at `rate` times real time (a video's playback
    /// rate, 1 for a camera). Call it often, and before each read.
    pub fn tick(&self, now: f64, rate: f64) {
        self.lock().tick(now, rate);
    }

    /// Note it before each read, and pass it with the read
    pub fn epoch(&self) -> u64 {
        self.lock().epoch()
    }

    /// The region to read, in video pixels; none for the whole frame
    pub fn crop(&self) -> Option<Roi> {
        self.lock().crop().map(Roi::from)
    }

    /// Takes a read of `crop()` of a `width` x `height` video, made at `epoch`
    ///
    /// # Errors
    ///
    /// Never: the game's start position is always legal
    pub fn on_read(&self, epoch: u64, detection: Detection, width: f64, height: f64) -> Result<Step, ChessError> {
        Ok(self.lock().on_read(epoch, &(&detection).into(), width, height)?.into())
    }

    /// Takes the read `Step::ReadAgain` asked for, in place of the first read
    ///
    /// # Errors
    ///
    /// Never: the game's start position is always legal
    pub fn on_reread(&self, epoch: u64, detection: Detection, width: f64, height: f64) -> Result<Step, ChessError> {
        Ok(self.lock().on_reread(epoch, &(&detection).into(), width, height)?.into())
    }

    /// Looks for the board afresh, e.g. in a new video
    pub fn reset_crop(&self) -> Vec<Event> {
        events_of(self.lock().reset_crop())
    }

    /// The board's region, or none to have the session find the board itself
    pub fn set_roi(&self, roi: Option<Roi>) -> Vec<Event> {
        events_of(self.lock().set_roi(roi.map(CoreRoi::from)))
    }

    /// The side the user plays in play mode, or none to read whichever side is to move
    pub fn set_color(&self, color: Option<Color>) {
        self.lock().set_color(color.map(CoreColor::from));
    }

    /// Changes the game other than by the board; the tracker starts again from it. Whether the game changed.
    ///
    /// # Errors
    ///
    /// If the new start FEN can't be read or isn't a legal position
    pub fn set_game(&self, change: GameChange) -> Result<bool, ChessError> {
        let change = session::GameChange {
            moves: change.moves,
            start: change.start,
            from_opponent: change.from_opponent,
            times: change.times,
        };
        Ok(self.lock().set_game(change)?)
    }

    /// Starts a new game, and the tracker afresh, from `start` or the game's start position
    ///
    /// # Errors
    ///
    /// If the new start FEN can't be read or isn't a legal position
    pub fn reset(&self, start: Option<String>) -> Result<(), ChessError> {
        Ok(self.lock().reset(start.as_deref())?)
    }

    /// The game so far as PGN, with any extra headers (e.g. White, Black, Event)
    ///
    /// # Errors
    ///
    /// Never: the game's start position is always legal
    pub fn pgn(&self, headers: Vec<Header>) -> Result<String, ChessError> {
        Ok(self.lock().pgn(&headers_of(headers))?)
    }
}

/// A move played, in UCI and SAN
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct PlayedMove {
    /// The move in UCI
    pub uci: String,
    /// The move in SAN
    pub san: String,
}

/// A game from its start position, keeping the moves played so they can be numbered and undone
#[derive(uniffi::Object)]
pub struct GameBoard(Mutex<chesscam_core::GameBoard>);

impl GameBoard {
    fn lock(&self) -> MutexGuard<'_, chesscam_core::GameBoard> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[uniffi::export]
impl GameBoard {
    /// A game with no moves yet from a FEN
    ///
    /// # Errors
    ///
    /// If the FEN can't be read or isn't a legal position
    #[uniffi::constructor]
    pub fn new(start: String) -> Result<Arc<Self>, ChessError> {
        Ok(Arc::new(Self(Mutex::new(chesscam_core::GameBoard::new(&start)?))))
    }

    /// The board after a game's moves (numbered SAN, as a Game keeps them), skipping any that aren't legal
    ///
    /// # Errors
    ///
    /// If the start FEN can't be read or isn't a legal position
    #[uniffi::constructor]
    pub fn from_moves(moves: String, start: String) -> Result<Arc<Self>, ChessError> {
        Ok(Arc::new(Self(Mutex::new(chesscam_core::make_board(&moves, &start)?))))
    }

    /// The start position, as FEN
    pub fn start(&self) -> String {
        self.lock().start.clone()
    }

    /// The position after the moves, as FEN
    pub fn fen(&self) -> String {
        self.lock().fen()
    }

    /// Numbered SAN from the start position, e.g. "1... e5 2. Nf3"
    pub fn moves(&self) -> String {
        self.lock().moves()
    }

    /// The last move in UCI, or "" before any move
    pub fn last_move(&self) -> String {
        self.lock().last_move()
    }

    /// The moves played, in order
    pub fn history(&self) -> Vec<PlayedMove> {
        self.lock().history.iter().map(|entry| PlayedMove { uci: make_uci(entry.mv), san: entry.san.clone() }).collect()
    }

    /// Every legal move, in UCI
    pub fn legal_moves(&self) -> Vec<String> {
        self.lock().position().legal_moves().into_iter().map(make_uci).collect()
    }

    /// Whether the side to move is in check
    pub fn is_check(&self) -> bool {
        self.lock().position().is_check()
    }

    /// The result as PGN writes it: 1-0, 0-1, 1/2-1/2, or * while the game goes on
    pub fn result(&self) -> String {
        make_outcome(self.lock().position().outcome()).to_string()
    }

    /// Plays a move in SAN; the move in UCI, or none if it isn't legal here
    pub fn play_san(&self, san: String) -> Option<String> {
        self.lock().play_san(&san).map(make_uci)
    }

    /// Plays a move in UCI; whether it was legal here
    pub fn play_uci(&self, uci: String) -> bool {
        self.lock().play_uci(&uci).is_some()
    }

    /// Takes back the last move, if any
    pub fn undo(&self) {
        self.lock().undo();
    }

    /// The game as the recorder keeps it, from this board
    pub fn game(&self, from_opponent: bool, times: Vec<f64>) -> Game {
        CoreGame::from_board(&self.lock(), from_opponent, times).into()
    }
}
