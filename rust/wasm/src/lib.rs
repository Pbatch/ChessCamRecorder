//! WebAssembly bindings of chesscam-core, wrapped by the TypeScript in src/ into @chesscam/recorder's API.
//!
//! Only numbers, typed arrays and strings cross: a move as one number (`Move::encode`), a 64x13 frame as a `Float64Array`
//! in square order, a board as an `Int8Array` of piece codes. Errors are thrown as strings, "fen:<fen>" or
//! "illegal:<reason>", which src/wasm/core.ts turns into `FenError` and `IllegalSetupError`.

use chesscam_core::autocrop::{self, AutoCrop};
use chesscam_core::bayesian::BayesianOptions;
use chesscam_core::beam::{BeamOptions, BeamTracker};
use chesscam_core::board::{Board, Color, Piece, ROLES, Square};
use chesscam_core::fit::{self, BoardFit, Roi};
use chesscam_core::game_board::GameBoard;
use chesscam_core::labels::FRAME_LEN;
use chesscam_core::model::Orientation;
use chesscam_core::play::{PlayOptions, PlayTracker, PlayWeights, TENSOR_NAMES};
use chesscam_core::position::{Move, Position, PositionError, Setup, make_fen, parse_fen};
use chesscam_core::session::{Detection, Event, GameChange, Session, SessionOptions, Step};
use chesscam_core::tracker::{MoveTracker, TrackedMove};
use chesscam_core::{game, model, pgn, read, san};
use wasm_bindgen::prelude::*;

fn throw(error: PositionError) -> JsValue {
    JsValue::from_str(&match error {
        PositionError::Fen(fen) => format!("fen:{}", fen.0),
        PositionError::Illegal(reason) => format!("illegal:{}", reason.name()),
    })
}

/// A piece as the TypeScript numbers it: 0 for an empty square, 1 to 6 for White's pawn to king, 7 to 12 for Black's
fn code(piece: Option<Piece>) -> i8 {
    piece.map_or(0, |piece| {
        let role = ROLES.iter().position(|&role| role == piece.role).and_then(|i| i8::try_from(i).ok()).unwrap_or(0);
        role + if piece.color == Color::White { 1 } else { 7 }
    })
}

/// The piece a code numbers
fn piece_of(code: i8) -> Option<Piece> {
    let color = if code > 6 { Color::Black } else { Color::White };
    let role = ROLES.get(usize::try_from((code - 1) % 6).ok()?)?;
    (1..=12).contains(&code).then_some(Piece::new(*role, color))
}

/// Each square's piece code, a1 to h8
fn codes(board: &Board) -> Vec<i8> {
    board.squares().map(|(_, piece)| code(piece)).collect()
}

fn board_of(squares: &[i8]) -> Result<Board, JsValue> {
    if squares.len() != 64 {
        return Err(JsValue::from_str("A board has 64 squares"));
    }
    let mut board = Board::empty();
    for (square, &piece) in Square::all().zip(squares) {
        board.set(square, piece_of(piece));
    }
    Ok(board)
}

/// A move counter, as a whole number
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "saturates, as move counters are small")]
const fn counter(value: f64) -> u32 {
    value as u32
}

const fn turn_of(white: bool) -> Color {
    if white { Color::White } else { Color::Black }
}

fn setup_of(
    squares: &[i8],
    white: bool,
    castling: u8,
    ep: i32,
    halfmoves: f64,
    fullmoves: f64,
) -> Result<Setup, JsValue> {
    Ok(Setup {
        board: board_of(squares)?,
        turn: turn_of(white),
        castling,
        ep_square: u8::try_from(ep).ok().and_then(Square::new),
        halfmoves: counter(halfmoves),
        fullmoves: counter(fullmoves),
    })
}

fn square_or_none(square: Option<Square>) -> i32 {
    square.map_or(-1, |square| i32::from(square.number()))
}

/// A legal position
#[wasm_bindgen]
pub struct WasmPosition(Position);

#[wasm_bindgen]
#[expect(clippy::missing_const_for_fn, reason = "wasm_bindgen can't export a const fn")]
impl WasmPosition {
    /// The position a FEN gives
    ///
    /// # Errors
    ///
    /// Throws "fen:<fen>" if the FEN can't be read, or "illegal:<reason>" if it isn't a legal position
    #[wasm_bindgen(js_name = fromFen)]
    pub fn from_fen(fen: &str) -> Result<Self, JsValue> {
        Position::from_fen(fen).map(WasmPosition).map_err(throw)
    }

    /// The position a FEN's fields give (as `parseFen` gives them, but the board as an `Int8Array`)
    ///
    /// # Errors
    ///
    /// Throws "illegal:<reason>" if they aren't a legal position, or a message if the board isn't 64 squares
    #[wasm_bindgen(js_name = fromSetup)]
    pub fn from_setup(
        squares: &[i8],
        white: bool,
        castling: u8,
        ep: i32,
        halfmoves: f64,
        fullmoves: f64,
    ) -> Result<Self, JsValue> {
        let setup = setup_of(squares, white, castling, ep, halfmoves, fullmoves)?;
        Position::from_setup(&setup).map(WasmPosition).map_err(|reason| throw(PositionError::Illegal(reason)))
    }

    /// Why the setup is not a legal position, if it isn't
    ///
    /// # Errors
    ///
    /// Throws a message if the board isn't 64 squares
    pub fn validate(
        squares: &[i8],
        white: bool,
        castling: u8,
        ep: i32,
        halfmoves: f64,
        fullmoves: f64,
    ) -> Result<Option<String>, JsValue> {
        let setup = setup_of(squares, white, castling, ep, halfmoves, fullmoves)?;
        Ok(Position::validate(&setup).map(|reason| reason.name().to_string()))
    }

    /// A copy, to play moves on
    #[must_use]
    pub fn copy(&self) -> Self {
        Self(self.0.clone())
    }

    /// The position as FEN, with the en passant square only if a pawn can legally take there
    #[must_use]
    pub fn fen(&self) -> String {
        self.0.fen()
    }

    /// What makes positions the same for repetition: the board, the side to move, castling and en passant
    #[must_use]
    pub fn key(&self) -> String {
        self.0.fen().split(' ').take(4).collect::<Vec<_>>().join(" ")
    }

    /// Each square's piece code, a1 to h8
    #[must_use]
    pub fn squares(&self) -> Vec<i8> {
        codes(&self.0.board)
    }

    /// Whether White is to move
    #[must_use]
    pub fn white(&self) -> bool {
        self.0.turn == Color::White
    }

    /// The castling rights: 1 white king's side, 2 white queen's side, 4 black king's side, 8 black queen's side
    #[must_use]
    pub fn castling(&self) -> u8 {
        self.0.castling
    }

    /// The square a pawn passed over on the last move, or -1
    #[must_use]
    pub fn ep(&self) -> i32 {
        square_or_none(self.0.ep_square)
    }

    /// Moves since the last capture or pawn move
    #[must_use]
    pub fn halfmoves(&self) -> u32 {
        self.0.halfmoves
    }

    /// The number of the move, from 1
    #[must_use]
    pub fn fullmoves(&self) -> u32 {
        self.0.fullmoves
    }

    /// Every legal move, encoded, by the square it is from
    #[wasm_bindgen(js_name = legalMoves)]
    pub fn legal_moves(&self) -> Vec<u32> {
        self.0.legal_moves().into_iter().map(Move::encode).collect()
    }

    /// Whether an encoded move is legal here
    #[wasm_bindgen(js_name = isLegal)]
    #[must_use]
    pub fn is_legal(&self, mv: u32) -> bool {
        self.0.is_legal(Move::decode(mv))
    }

    /// Plays a legal move
    ///
    /// # Errors
    ///
    /// Throws a message for a move that isn't legal here
    pub fn play(&mut self, mv: u32) -> Result<(), JsValue> {
        let mv = Move::decode(mv);
        if !self.0.is_legal(mv) {
            return Err(JsValue::from_str(&format!("Illegal move: {}", san::make_uci(mv))));
        }
        self.0.play(mv);
        Ok(())
    }

    /// Whether the side to move is in check
    #[wasm_bindgen(js_name = isCheck)]
    #[must_use]
    pub fn is_check(&self) -> bool {
        self.0.is_check()
    }

    /// Whether the side to move is checkmated
    #[wasm_bindgen(js_name = isCheckmate)]
    #[must_use]
    pub fn is_checkmate(&self) -> bool {
        self.0.is_checkmate()
    }

    /// Whether the side to move is stalemated
    #[wasm_bindgen(js_name = isStalemate)]
    #[must_use]
    pub fn is_stalemate(&self) -> bool {
        self.0.is_stalemate()
    }

    /// Whether neither side has the pieces to mate
    #[wasm_bindgen(js_name = isInsufficientMaterial)]
    #[must_use]
    pub fn is_insufficient_material(&self) -> bool {
        self.0.is_insufficient_material()
    }

    /// -1 while the game goes on, 0 for a draw, 1 if White won, 2 if Black did
    #[must_use]
    pub fn outcome(&self) -> i32 {
        self.0.outcome().map_or(-1, |outcome| match outcome.winner {
            None => 0,
            Some(Color::White) => 1,
            Some(Color::Black) => 2,
        })
    }

    /// The en passant square if a pawn can legally take there, or -1
    #[wasm_bindgen(js_name = legalEpSquare)]
    #[must_use]
    pub fn legal_ep_square(&self) -> i32 {
        square_or_none(self.0.legal_ep_square())
    }

    /// The SAN of a legal move
    ///
    /// # Errors
    ///
    /// Throws a message for a move that isn't legal here
    #[wasm_bindgen(js_name = makeSan)]
    pub fn make_san(&self, mv: u32) -> Result<String, JsValue> {
        let mv = Move::decode(mv);
        if !self.0.is_legal(mv) {
            return Err(JsValue::from_str(&format!("Illegal move: {}", san::make_uci(mv))));
        }
        Ok(san::make_san(&self.0, mv))
    }

    /// The move, or -1 if the SAN names no legal move, or more than one
    #[wasm_bindgen(js_name = parseSan)]
    #[must_use]
    pub fn parse_san(&self, text: &str) -> i32 {
        san::parse_san(&self.0, text).map_or(-1, |mv| mv.encode().cast_signed())
    }
}

/// A FEN's fields: the 64 squares, then turn (1 for White), castling, en passant square (-1 for none), halfmoves and
/// fullmoves
///
/// # Errors
///
/// Throws "fen:<fen>" if the FEN can't be read
#[wasm_bindgen(js_name = parseFen)]
pub fn parse_fen_fields(fen: &str) -> Result<Vec<f64>, JsValue> {
    let setup = parse_fen(fen).map_err(|error| throw(PositionError::Fen(error)))?;
    let mut out: Vec<f64> = codes(&setup.board).into_iter().map(f64::from).collect();
    out.extend([
        if setup.turn == Color::White { 1.0 } else { 0.0 },
        f64::from(setup.castling),
        f64::from(square_or_none(setup.ep_square)),
        f64::from(setup.halfmoves),
        f64::from(setup.fullmoves),
    ]);
    Ok(out)
}

/// The FEN of a setup's fields, as `parseFen` gives them but the board as an `Int8Array`
///
/// # Errors
///
/// Throws a message if the board isn't 64 squares
#[wasm_bindgen(js_name = makeFen)]
pub fn make_fen_fields(
    squares: &[i8],
    white: bool,
    castling: u8,
    ep: i32,
    halfmoves: f64,
    fullmoves: f64,
) -> Result<String, JsValue> {
    Ok(make_fen(&setup_of(squares, white, castling, ep, halfmoves, fullmoves)?))
}

/// The board part of a FEN, rank 8 first
///
/// # Errors
///
/// Throws a message if the board isn't 64 squares
#[wasm_bindgen(js_name = makeBoardFen)]
pub fn make_board_fen_of(squares: &[i8]) -> Result<String, JsValue> {
    Ok(board_of(squares)?.fen())
}

/// The piece codes the board part of a FEN gives, a1 to h8, or nothing if it can't be read
#[wasm_bindgen(js_name = parseBoardFen)]
#[must_use]
pub fn parse_board_fen_of(text: &str) -> Option<Vec<i8>> {
    Board::from_fen(text).map(|board| codes(&board))
}

/// The move, or -1 if the text isn't UCI
#[wasm_bindgen(js_name = parseUci)]
#[must_use]
pub fn parse_uci(text: &str) -> i32 {
    san::parse_uci(text).map_or(-1, |mv| mv.encode().cast_signed())
}

/// An encoded move in UCI
#[wasm_bindgen(js_name = makeUci)]
#[must_use]
pub fn make_uci(mv: u32) -> String {
    san::make_uci(Move::decode(mv))
}

/// The SAN in PGN move text, without numbers, comments or the result
#[wasm_bindgen(js_name = parseMoveText)]
#[must_use]
pub fn parse_move_text(text: &str) -> Vec<String> {
    pgn::parse_move_text(text)
}

/// Seconds as H:MM:SS, for [%emt] and [%clk]
#[wasm_bindgen(js_name = makeClock)]
#[must_use]
pub fn make_clock(seconds: f64) -> String {
    pgn::make_clock(seconds)
}

/// A game from its start position, keeping the moves played so they can be numbered and undone
#[wasm_bindgen]
pub struct WasmGameBoard(GameBoard);

#[wasm_bindgen]
impl WasmGameBoard {
    /// A game with no moves yet from a FEN
    ///
    /// # Errors
    ///
    /// Throws "fen:<fen>" if the FEN can't be read, or "illegal:<reason>" if it isn't a legal position
    #[wasm_bindgen(constructor)]
    pub fn new(start: &str) -> Result<Self, JsValue> {
        GameBoard::new(start).map(WasmGameBoard).map_err(throw)
    }

    /// The board for a start position and numbered SAN, skipping moves that are not legal
    ///
    /// # Errors
    ///
    /// Throws "fen:<fen>" if the FEN can't be read, or "illegal:<reason>" if it isn't a legal position
    #[wasm_bindgen(js_name = makeBoard)]
    pub fn make_board(moves: &str, start: &str) -> Result<Self, JsValue> {
        GameBoard::from_moves(start, moves).map(WasmGameBoard).map_err(throw)
    }

    /// A copy, to play moves on
    #[must_use]
    pub fn copy(&self) -> Self {
        Self(self.0.clone())
    }

    /// The start position, as FEN
    #[must_use]
    pub fn start(&self) -> String {
        self.0.start.clone()
    }

    /// The position after the moves, as FEN
    #[must_use]
    pub fn fen(&self) -> String {
        self.0.fen()
    }

    /// The last move in UCI, or "" before any move
    #[wasm_bindgen(js_name = lastMove)]
    #[must_use]
    pub fn last_move(&self) -> String {
        self.0.last_move()
    }

    /// Numbered SAN from the start position, e.g. "1... e5 2. Nf3"
    #[must_use]
    pub fn moves(&self) -> String {
        self.0.moves()
    }

    /// The moves played, in SAN
    #[wasm_bindgen(js_name = historySans)]
    #[must_use]
    pub fn history_sans(&self) -> Vec<String> {
        self.0.history.iter().map(|entry| entry.san.clone()).collect()
    }

    /// The moves played, encoded
    #[wasm_bindgen(js_name = historyMoves)]
    #[must_use]
    pub fn history_moves(&self) -> Vec<u32> {
        self.0.history.iter().map(|entry| entry.mv.encode()).collect()
    }

    /// The position after the moves
    #[must_use]
    pub fn position(&self) -> WasmPosition {
        WasmPosition(self.0.position().clone())
    }

    /// The move played, or -1 if the SAN is not legal here
    #[wasm_bindgen(js_name = playSan)]
    pub fn play_san(&mut self, san: &str) -> i32 {
        self.0.play_san(san).map_or(-1, |mv| mv.encode().cast_signed())
    }

    /// The move played, or -1 if the UCI is not legal here
    #[wasm_bindgen(js_name = playUci)]
    pub fn play_uci(&mut self, uci: &str) -> i32 {
        self.0.play_uci(uci).map_or(-1, |mv| mv.encode().cast_signed())
    }

    /// Takes back the last move, if any
    pub fn undo(&mut self) {
        self.0.undo();
    }

    /// The last one or two moves, numbered, e.g. "3...Nc6 4.Bb5"
    #[wasm_bindgen(js_name = moveText)]
    #[must_use]
    pub fn move_text(&self) -> String {
        self.0.move_text()
    }
}

/// The times of the moves `after` shares with the game (`before`, timed by `times`), from the start
///
/// # Errors
///
/// Throws "fen:<fen>" if the FEN can't be read, or "illegal:<reason>" if it isn't a legal position
#[wasm_bindgen(js_name = keptTimes)]
pub fn kept_times(start: &str, before: &str, times: &[f64], after: &str) -> Result<Vec<f64>, JsValue> {
    let (before, after) = (board(start, before)?, board(start, after)?);
    Ok(game::kept_times(&before, times, &after))
}

/// The times of the moves of `after`, given those of the game `before` (see `chesscam_core::game::update_times`).
/// `ago` has NaN where a move has no time.
///
/// # Errors
///
/// Throws "fen:<fen>" if the FEN can't be read, or "illegal:<reason>" if it isn't a legal position
#[wasm_bindgen(js_name = updateTimes)]
pub fn update_times(
    start: &str,
    before: &str,
    times: &[f64],
    after: &str,
    elapsed: Option<f64>,
    ago: &[f64],
) -> Result<Vec<f64>, JsValue> {
    let (before, after) = (board(start, before)?, board(start, after)?);
    let ago: Vec<Option<f64>> = ago.iter().map(|&a| (!a.is_nan()).then_some(a)).collect();
    Ok(game::update_times(&before, times, &after, elapsed, &ago))
}

/// Full PGN for export, with the seven standard tags plus the headers `keys` and `values`, and with each move's time
///
/// # Errors
///
/// Throws "fen:<fen>" if the FEN can't be read, or "illegal:<reason>" if it isn't a legal position
#[wasm_bindgen(js_name = makePgn)]
pub fn make_pgn(
    start: &str,
    moves: &str,
    times: &[f64],
    keys: Vec<String>,
    values: Vec<String>,
) -> Result<String, JsValue> {
    let headers: Vec<(String, String)> = keys.into_iter().zip(values).collect();
    Ok(game::make_pgn(&board(start, moves)?, times, &headers))
}

fn board(start: &str, moves: &str) -> Result<GameBoard, JsValue> {
    GameBoard::from_moves(start, moves).map_err(throw)
}

/// What a tracker shows: the game, and when each move was played in ms (NaN for none)
#[wasm_bindgen]
pub struct WasmTracked(TrackedMove);

#[wasm_bindgen]
impl WasmTracked {
    /// The game
    #[must_use]
    pub fn board(&self) -> WasmGameBoard {
        WasmGameBoard(self.0.board.clone())
    }

    /// When each move was played, in ms, NaN for none
    #[must_use]
    pub fn times(&self) -> Vec<f64> {
        self.0.times.iter().map(|t| t.unwrap_or(f64::NAN)).collect()
    }
}

/// A tracker given the app's game as text each frame, as the TypeScript API has it: it starts again from the game
/// whenever that isn't the game it last showed
struct Following<T> {
    tracker: T,
    /// The start and moves of the game the tracker follows
    known: Option<(String, String)>,
}

impl<T: MoveTracker> Following<T> {
    const fn new(tracker: T) -> Self {
        Self { tracker, known: None }
    }

    fn update(&mut self, frame: &[f64], now: f64, start: &str, moves: &str) -> Result<Option<WasmTracked>, JsValue> {
        if self.known.as_ref().is_none_or(|(s, m)| s != start || m != moves) {
            self.tracker.restart(&board(start, moves)?);
            self.known = Some((start.to_string(), moves.to_string()));
        }
        let shown = self.tracker.update(frame_of(frame)?, now);
        if let Some(shown) = &shown {
            self.known = Some((start.to_string(), shown.board.moves()));
        }
        Ok(shown.map(WasmTracked))
    }
}

/// The tracker of every mode but play (`chesscam_core::beam`)
#[wasm_bindgen]
pub struct WasmBeamTracker(Following<BeamTracker>);

#[wasm_bindgen]
impl WasmBeamTracker {
    /// A tracker with the Bayesian trackers' settings and the beam's
    #[wasm_bindgen(constructor)]
    #[must_use]
    pub fn new(move_chance: f64, threshold: f64, flip_chance: f64, width: u32, margin: f64) -> Self {
        Self(Following::new(BeamTracker::new(
            BayesianOptions { move_chance, threshold, flip_chance },
            BeamOptions { width: width as usize, margin },
        )))
    }

    /// `update` is a 64x13 frame in square order, and the game is the app's: its start position and moves. Returns the
    /// game to show, if it changed.
    ///
    /// # Errors
    ///
    /// Throws "fen:<fen>" if the FEN can't be read, "illegal:<reason>" if it isn't a legal position, or an error if the
    /// frame isn't 64x13 numbers
    pub fn update(
        &mut self,
        update: &[f64],
        now: f64,
        start: &str,
        moves: &str,
    ) -> Result<Option<WasmTracked>, JsValue> {
        self.0.update(update, now, start, moves)
    }

    /// How many histories are kept
    #[wasm_bindgen(js_name = historyCount)]
    #[must_use]
    pub fn history_count(&self) -> usize {
        self.0.tracker.histories().len()
    }

    /// A history's moves after the final ones in SAN, by its index, best first
    #[wasm_bindgen(js_name = historySans)]
    #[must_use]
    pub fn history_sans(&self, index: usize) -> Vec<String> {
        let tracker = &self.0.tracker;
        tracker.sans(&tracker.histories()[index]).0
    }

    /// When each of a history's moves was played, in ms
    #[wasm_bindgen(js_name = historyTimes)]
    #[must_use]
    pub fn history_times(&self, index: usize) -> Vec<f64> {
        self.0.tracker.histories()[index].times.clone()
    }

    /// A history's score, as a log-probability
    #[wasm_bindgen(js_name = historyScore)]
    #[must_use]
    pub fn history_score(&self, index: usize) -> f64 {
        self.0.tracker.histories()[index].score
    }

    /// The move a history shows provisionally in SAN, if any
    #[wasm_bindgen(js_name = historyGreedy)]
    #[must_use]
    pub fn history_greedy(&self, index: usize) -> Option<String> {
        let tracker = &self.0.tracker;
        tracker.sans(&tracker.histories()[index]).1
    }

    /// The position after a history's moves, as FEN
    #[wasm_bindgen(js_name = historyFen)]
    #[must_use]
    pub fn history_fen(&self, index: usize) -> String {
        self.0.tracker.histories()[index].position.fen()
    }
}

const fn color_option(color: i32) -> Option<Color> {
    match color {
        0 => Some(Color::White),
        1 => Some(Color::Black),
        _ => None,
    }
}

/// Play mode's tracker (`chesscam_core::play`)
#[wasm_bindgen]
pub struct WasmPlayTracker(Following<PlayTracker>);

#[wasm_bindgen]
impl WasmPlayTracker {
    /// `color` 0 for White, 1 for Black, -1 for whichever side is to move; with the built-in weights
    ///
    /// # Errors
    ///
    /// Throws a message if the built-in weights don't fit the network, which tests/session.rs rules out
    #[wasm_bindgen(constructor)]
    pub fn new(color: i32, tau: f64, hold: u32) -> Result<Self, JsValue> {
        let options = PlayOptions { color: color_option(color), tau, hold };
        let tracker = PlayTracker::new(&PlayWeights::default_weights(), options)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self(Following::new(tracker)))
    }

    /// The weights' tensors, in the order the constructor takes them
    #[wasm_bindgen(js_name = tensorNames)]
    #[must_use]
    pub fn tensor_names() -> Vec<String> {
        TENSOR_NAMES.iter().map(std::string::ToString::to_string).collect()
    }

    /// `update` is a 64x13 frame in square order, and the game is the app's: its start position and moves. Returns the
    /// game with the user's move, once the tracker is sure of it.
    ///
    /// # Errors
    ///
    /// Throws "fen:<fen>" if the FEN can't be read, "illegal:<reason>" if it isn't a legal position, or an error if the
    /// frame isn't 64x13 numbers
    pub fn update(
        &mut self,
        update: &[f64],
        now: f64,
        start: &str,
        moves: &str,
    ) -> Result<Option<WasmTracked>, JsValue> {
        self.0.update(update, now, start, moves)
    }

    /// The side the user plays: 0 for White, 1 for Black, -1 for whichever side is to move
    #[wasm_bindgen(js_name = setColor)]
    pub fn set_color(&mut self, color: i32) {
        self.0.tracker.set_color(color_option(color));
    }

    /// Forgets every frame, and looks for a move in the game afresh
    pub fn reset(&mut self) {
        self.0.tracker.reset();
    }
}

/// A fit as 10 numbers: the corners a8, h8, h1, a1 as x, y pairs, then inliers and sigma
fn fit_to_vec(fit: &BoardFit) -> Vec<f64> {
    let mut out: Vec<f64> = fit.corners.iter().flatten().copied().collect();
    out.push(f64::from(fit.inliers));
    out.push(fit.sigma);
    out
}

/// The values as `N` numbers, or a thrown error if there aren't exactly `N`. Every slice from JavaScript is checked
/// before it is indexed: a panic traps, and in a method it leaves the object borrowed, so every later call on it throws.
fn exact<const N: usize>(values: &[f64], what: &str) -> Result<[f64; N], JsValue> {
    values.try_into().map_err(|_| JsValue::from_str(&format!("{what} needs {N} numbers, not {}", values.len())))
}

/// A 64x13 frame, checked to be one
fn frame_of(frame: &[f64]) -> Result<&[f64], JsValue> {
    if frame.len() == FRAME_LEN {
        Ok(frame)
    } else {
        Err(JsValue::from_str(&format!("A frame needs {FRAME_LEN} numbers, not {}", frame.len())))
    }
}

fn corners_of(values: &[f64]) -> Result<[[f64; 2]; 4], JsValue> {
    let [ax, ay, bx, by, cx, cy, dx, dy] = exact(values, "Four corners")?;
    Ok([[ax, ay], [bx, by], [cx, cy], [dx, dy]])
}

fn fit_of(values: &[f64]) -> Result<BoardFit, JsValue> {
    let [ax, ay, bx, by, cx, cy, dx, dy, inliers, sigma] = exact(values, "A fit")?;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "inliers are a count of squares, as fitBoard gave it"
    )]
    let inliers = inliers as u32;
    Ok(BoardFit { corners: [[ax, ay], [bx, by], [cx, cy], [dx, dy]], inliers, sigma })
}

fn roi_to_vec(roi: Roi) -> Vec<f64> {
    vec![roi.x, roi.y, roi.width, roi.height]
}

/// The board fitted to the model's square positions for a read of a region of the video, as 10 numbers: the corners
/// a8, h8, h1, a1 as x, y pairs, then inliers and sigma
#[wasm_bindgen(js_name = fitBoard)]
#[must_use]
pub fn fit_board(positions: &[f32], x: f64, y: f64, width: f64, height: f64) -> Option<Vec<f64>> {
    fit::fit_board(positions, Roi { x, y, width, height }).map(|fit| fit_to_vec(&fit))
}

/// Whether a fit (as `fitBoard` gives it) is surely of a board
///
/// # Errors
///
/// Throws if the fit isn't 10 numbers
#[wasm_bindgen(js_name = goodFit)]
pub fn good_fit(fit: &[f64]) -> Result<bool, JsValue> {
    Ok(fit::good_fit(Some(&fit_of(fit)?)))
}

/// Whether four corners, as x, y pairs, make a convex shape
///
/// # Errors
///
/// Throws if the corners aren't 8 numbers
#[wasm_bindgen]
pub fn convex(corners: &[f64]) -> Result<bool, JsValue> {
    Ok(fit::convex(&corners_of(corners)?))
}

/// The rectangle around four corners, as x, y, width, height
///
/// # Errors
///
/// Throws if the corners aren't 8 numbers
#[wasm_bindgen(js_name = boundingBox)]
pub fn bounding_box(corners: &[f64]) -> Result<Vec<f64>, JsValue> {
    Ok(roi_to_vec(fit::bounding_box(&corners_of(corners)?)))
}

/// The direction of rank 8 from a board's corners, as x, y
///
/// # Errors
///
/// Throws if the corners aren't 8 numbers
#[wasm_bindgen(js_name = boardDirection)]
pub fn board_direction(corners: &[f64]) -> Result<Vec<f64>, JsValue> {
    Ok(fit::board_direction(&corners_of(corners)?).to_vec())
}

/// A point mapped by a homography, given as its 9 entries row by row
#[wasm_bindgen]
#[must_use]
pub fn project(h: &[f64], x: f64, y: f64) -> Vec<f64> {
    fit::project(&fit::homography(h), [x, y]).to_vec()
}

/// A box padded by `pad` of its size on every side, and above by at least `top_width_pad` of its width
#[wasm_bindgen(js_name = padBox)]
#[must_use]
pub fn pad_box(x: f64, y: f64, width: f64, height: f64, pad: f64, top_width_pad: f64) -> Vec<f64> {
    roi_to_vec(autocrop::pad_box(Roi { x, y, width, height }, pad, top_width_pad))
}

/// The crop's padding (PAD, `TOP_WIDTH_PAD`) and how long a board may go unseen before it counts as lost (`LOST_MS`)
#[wasm_bindgen(js_name = cropSettings)]
#[must_use]
pub fn crop_settings() -> Vec<f64> {
    vec![autocrop::PAD, autocrop::TOP_WIDTH_PAD, autocrop::LOST_MS]
}

/// Finds the board and keeps a crop around it (`chesscam_core::autocrop`)
#[wasm_bindgen]
pub struct WasmAutoCrop(AutoCrop);

#[wasm_bindgen]
impl WasmAutoCrop {
    /// A crop that starts by reading the whole frame
    #[wasm_bindgen(constructor)]
    #[expect(clippy::new_without_default, reason = "JavaScript makes one with new, not Default")]
    #[must_use]
    pub fn new() -> Self {
        Self(AutoCrop::new())
    }

    /// The crop as x, y, width, height, or nothing before a board is found
    pub fn roi(&self) -> Option<Vec<f64>> {
        self.0.roi.map(roi_to_vec)
    }

    /// Starts looking for the board again
    pub fn reset(&mut self) {
        self.0.reset();
    }

    /// While looking for the board, a crop to read the frame again in, from a rough fit of the whole frame
    ///
    /// # Errors
    ///
    /// Throws if the fit isn't 10 numbers
    pub fn propose(&self, fit: Option<Box<[f64]>>, width: f64, height: f64) -> Result<Option<Vec<f64>>, JsValue> {
        let fit = option_of(fit, fit_of)?;
        Ok(self.0.propose(fit.as_ref(), width, height).map(roi_to_vec))
    }

    /// Moves the crop for a read's fit; whether the read is of the board's crop with a good fit, and so to be used
    ///
    /// # Errors
    ///
    /// Throws if the fit isn't 10 numbers
    pub fn update(&mut self, fit: Option<Box<[f64]>>, width: f64, height: f64, now: f64) -> Result<bool, JsValue> {
        let fit = option_of(fit, fit_of)?;
        Ok(self.0.update(fit.as_ref(), width, height, now))
    }
}

/// The most likely board for a 64x13 state, with exactly one king per side, as piece codes
#[wasm_bindgen(js_name = stateToBoard)]
#[must_use]
pub fn state_to_board(state: &[f64]) -> Vec<i8> {
    codes(&read::state_to_board(state))
}

/// The kings' squares (black, white) with the highest combined score
#[wasm_bindgen(js_name = kingSquares)]
#[must_use]
pub fn king_squares(state: &[f64]) -> Vec<u32> {
    let (black, white) = read::king_squares(state);
    vec![u32::from(black.number()), u32::from(white.number())]
}

/// The model's probabilities, in FEN order, as a 64x13 frame in square order
#[wasm_bindgen(js_name = toUpdate)]
#[must_use]
pub fn to_update(probs: &[f32]) -> Vec<f64> {
    model::to_update(probs)
}

/// The direction of rank 8 in video pixels, from the attention centroids in FEN order
#[wasm_bindgen(js_name = toDirection)]
#[must_use]
pub fn to_direction(centroids: &[f32], width: f64, height: f64) -> Vec<f64> {
    model::to_direction(centroids, width, height).to_vec()
}

/// The square names of the region's corners, clockwise from the top left, for a direction of rank 8
#[wasm_bindgen(js_name = getOrientation)]
#[must_use]
pub fn get_orientation(x: f64, y: f64) -> Vec<String> {
    corner_names(Orientation::of([x, y]))
}

/// The square names of the region's corners, clockwise from the top left
fn corner_names(orientation: Orientation) -> Vec<String> {
    orientation.corners().iter().map(std::string::ToString::to_string).collect()
}

fn roi_of(values: &[f64]) -> Result<Roi, JsValue> {
    let [x, y, width, height] = exact(values, "A region")?;
    Ok(Roi { x, y, width, height })
}

/// An optional fit or region from JavaScript, checked
fn option_of<T>(values: Option<Box<[f64]>>, of: fn(&[f64]) -> Result<T, JsValue>) -> Result<Option<T>, JsValue> {
    values.map(|values| of(&values)).transpose()
}

/// What became of a read: `kind` 0 dropped (stale or paused), 1 read again in `readAgain()`, 2 not finite, 3 taken.
///
/// A taken read says what changed, in the order to report it: the crop, the board's orientation, then the game.
#[wasm_bindgen]
pub struct WasmStep {
    kind: u8,
    read_again: Option<Roi>,
    roi_changed: bool,
    roi: Option<Roi>,
    orientation: Option<Orientation>,
    game: bool,
}

impl WasmStep {
    fn of(step: Step) -> Self {
        let mut out = Self { kind: 0, read_again: None, roi_changed: false, roi: None, orientation: None, game: false };
        match step {
            Step::Ignored => {}
            Step::ReadAgain(roi) => {
                out.kind = 1;
                out.read_again = Some(roi);
            }
            Step::NonFinite => out.kind = 2,
            Step::Read(events) => {
                out.kind = 3;
                for event in events {
                    match event {
                        Event::Roi(roi) => {
                            out.roi_changed = true;
                            out.roi = roi;
                        }
                        Event::Orientation(corners) => out.orientation = Some(corners),
                        Event::Update(_) => out.game = true,
                    }
                }
            }
        }
        out
    }
}

#[wasm_bindgen]
#[expect(clippy::missing_const_for_fn, reason = "wasm_bindgen can't export a const fn")]
impl WasmStep {
    /// 0 dropped, 1 read again, 2 not finite, 3 taken
    #[must_use]
    pub fn kind(&self) -> u8 {
        self.kind
    }

    /// The region to read the frame again in, as x, y, width, height
    #[wasm_bindgen(js_name = readAgain)]
    pub fn read_again(&self) -> Option<Vec<f64>> {
        self.read_again.map(roi_to_vec)
    }

    /// Whether the crop changed
    #[wasm_bindgen(js_name = roiChanged)]
    #[must_use]
    pub fn roi_changed(&self) -> bool {
        self.roi_changed
    }

    /// The new crop, if it changed to one
    pub fn roi(&self) -> Option<Vec<f64>> {
        self.roi.map(roi_to_vec)
    }

    /// The board's corners, if its orientation changed
    #[must_use]
    pub fn orientation(&self) -> Option<Vec<String>> {
        self.orientation.map(corner_names)
    }

    /// Whether the game changed
    #[wasm_bindgen(js_name = gameChanged)]
    #[must_use]
    pub fn game_changed(&self) -> bool {
        self.game
    }
}

/// The recorder's per-frame logic (`chesscam_core::session`); the page runs the loop and the model
#[wasm_bindgen]
pub struct WasmSession(Session);

fn detection_of(update: &[f64], direction: Option<Box<[f64]>>, fit: Option<Box<[f64]>>) -> Result<Detection, JsValue> {
    Ok(Detection {
        update: frame_of(update)?.to_vec(),
        direction: option_of(direction, |values| exact(values, "A direction"))?,
        fit: option_of(fit, fit_of)?,
    })
}

#[wasm_bindgen]
#[expect(clippy::missing_const_for_fn, reason = "wasm_bindgen can't export a const fn")]
impl WasmSession {
    /// `color` 0 for White, 1 for Black, -1 for whichever side is to move; `roi` x, y, width, height
    ///
    /// # Errors
    ///
    /// Throws "fen:<fen>" if the FEN can't be read, or "illegal:<reason>" if it isn't a legal position
    #[wasm_bindgen(constructor)]
    pub fn new(
        start: &str,
        timed: bool,
        play: bool,
        color: i32,
        locates: bool,
        roi: Option<Box<[f64]>>,
    ) -> Result<Self, JsValue> {
        let options = SessionOptions {
            start: start.to_string(),
            timed,
            play,
            color: color_option(color),
            locates,
            roi: option_of(roi, roi_of)?,
        };
        Session::new(&options).map(WasmSession).map_err(throw)
    }

    /// Starts or resumes reading the board
    pub fn start(&mut self) {
        self.0.start();
    }

    /// Stops reading the board until `start()`
    pub fn pause(&mut self) {
        self.0.pause();
    }

    /// Whether it is reading the board, rather than paused
    #[must_use]
    pub fn playing(&self) -> bool {
        self.0.playing()
    }

    /// Moves the play clock on to `now` (ms), at `rate` times real time
    pub fn tick(&mut self, now: f64, rate: f64) {
        self.0.tick(now, rate);
    }

    /// The epoch, as a u32 so it crosses as a number
    #[must_use]
    #[expect(clippy::cast_possible_truncation, reason = "full_epoch matches it back to the whole epoch")]
    pub fn epoch(&self) -> u32 {
        self.0.epoch() as u32
    }

    /// The region to read, as x, y, width, height; nothing for the whole frame
    pub fn crop(&self) -> Option<Vec<f64>> {
        self.0.crop().map(roi_to_vec)
    }

    #[expect(clippy::cast_possible_truncation, reason = "compared as epoch() gave it")]
    const fn full_epoch(&self, epoch: u32) -> u64 {
        if epoch == self.0.epoch() as u32 { self.0.epoch() } else { u64::MAX }
    }

    /// A read: the 64x13 frame in square order, rank 8's direction (x, y) and the board's fit (as fitBoard gives it),
    /// if the model gave them
    ///
    /// # Errors
    ///
    /// Throws if the frame isn't 64x13 numbers, the direction 2 or the fit 10
    #[wasm_bindgen(js_name = onRead)]
    pub fn on_read(
        &mut self,
        epoch: u32,
        update: &[f64],
        direction: Option<Box<[f64]>>,
        fit: Option<Box<[f64]>>,
        width: f64,
        height: f64,
    ) -> Result<WasmStep, JsValue> {
        let epoch = self.full_epoch(epoch);
        Ok(WasmStep::of(self.0.on_read(epoch, &detection_of(update, direction, fit)?, width, height)))
    }

    /// The read a step that reads again asked for, in place of the first read
    ///
    /// # Errors
    ///
    /// Throws if the frame isn't 64x13 numbers, the direction 2 or the fit 10
    #[wasm_bindgen(js_name = onReread)]
    pub fn on_reread(
        &mut self,
        epoch: u32,
        update: &[f64],
        direction: Option<Box<[f64]>>,
        fit: Option<Box<[f64]>>,
        width: f64,
        height: f64,
    ) -> Result<WasmStep, JsValue> {
        let epoch = self.full_epoch(epoch);
        Ok(WasmStep::of(self.0.on_reread(epoch, &detection_of(update, direction, fit)?, width, height)))
    }

    /// Looks for the board afresh; whether the crop was dropped (to report as null)
    #[wasm_bindgen(js_name = resetCrop)]
    pub fn reset_crop(&mut self) -> bool {
        !self.0.reset_crop().is_empty()
    }

    /// The board's region as x, y, width, height, or nothing to find it; whether the crop was dropped
    ///
    /// # Errors
    ///
    /// Throws if the region isn't 4 numbers
    #[wasm_bindgen(js_name = setRoi)]
    pub fn set_roi(&mut self, roi: Option<Box<[f64]>>) -> Result<bool, JsValue> {
        Ok(!self.0.set_roi(option_of(roi, roi_of)?).is_empty())
    }

    /// The side the user plays: 0 for White, 1 for Black, -1 for whichever side is to move
    #[wasm_bindgen(js_name = setColor)]
    pub fn set_color(&mut self, color: i32) {
        self.0.set_color(color_option(color));
    }

    /// Changes the game other than by the board; whether it changed
    ///
    /// # Errors
    ///
    /// Throws "fen:<fen>" if the FEN can't be read, or "illegal:<reason>" if it isn't a legal position
    #[wasm_bindgen(js_name = setGame)]
    pub fn set_game(
        &mut self,
        moves: &str,
        start: Option<String>,
        from_opponent: bool,
        times: Option<Box<[f64]>>,
    ) -> Result<bool, JsValue> {
        let change = GameChange { moves: moves.to_string(), start, from_opponent, times: times.map(|t| t.to_vec()) };
        self.0.set_game(change).map_err(throw)
    }

    /// Starts a new game, and the tracker afresh, from `start` or the game's start position
    ///
    /// # Errors
    ///
    /// Throws "fen:<fen>" if the FEN can't be read, or "illegal:<reason>" if it isn't a legal position
    #[expect(clippy::needless_pass_by_value, reason = "wasm_bindgen passes an optional string by value")]
    pub fn reset(&mut self, start: Option<String>) -> Result<(), JsValue> {
        self.0.reset(start.as_deref()).map_err(throw)
    }

    /// The game so far as PGN, with the headers `keys` and `values`
    #[must_use]
    pub fn pgn(&self, keys: Vec<String>, values: Vec<String>) -> String {
        let headers: Vec<(String, String)> = keys.into_iter().zip(values).collect();
        self.0.pgn(&headers)
    }

    /// The game's position, as FEN
    #[wasm_bindgen(js_name = gameFen)]
    #[must_use]
    pub fn game_fen(&self) -> String {
        self.0.board().fen()
    }

    /// The game's moves, as numbered SAN
    #[wasm_bindgen(js_name = gameMoves)]
    #[must_use]
    pub fn game_moves(&self) -> String {
        self.0.board().moves()
    }

    /// The game's start position, as FEN
    #[wasm_bindgen(js_name = gameStart)]
    #[must_use]
    pub fn game_start(&self) -> String {
        self.0.board().start.clone()
    }

    /// The game's last move in UCI, or ""
    #[wasm_bindgen(js_name = gameLastMove)]
    #[must_use]
    pub fn game_last_move(&self) -> String {
        self.0.board().last_move()
    }

    /// Whether the game's last move came from outside the board
    #[wasm_bindgen(js_name = gameFromOpponent)]
    #[must_use]
    pub fn game_from_opponent(&self) -> bool {
        self.0.from_opponent()
    }

    /// For a timed game, the ms since recording started at each move
    #[wasm_bindgen(js_name = gameTimes)]
    #[must_use]
    pub fn game_times(&self) -> Vec<f64> {
        self.0.times().to_vec()
    }
}

/// Play mode's built-in weights, end to end in `tensorNames()` order, to check against src/test/playWeights.ts
#[wasm_bindgen(js_name = defaultPlayWeights)]
#[must_use]
pub fn default_play_weights() -> Vec<f32> {
    PlayWeights::default_weights().tensors.concat()
}
