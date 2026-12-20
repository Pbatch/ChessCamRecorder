//! WebAssembly bindings of chesscam-core, wrapped by the TypeScript in src/ into @chesscam/recorder's API.
//!
//! Only numbers, typed arrays and strings cross: a move as one number (Move::encode), a 64x13 frame as a Float64Array
//! in square order, a board as an Int8Array of piece codes. Errors are thrown as strings, "fen:<fen>" or
//! "illegal:<reason>", which src/wasm/core.ts turns into FenError and IllegalSetupError.

use chesscam_core::autocrop::{self, AutoCrop};
use chesscam_core::bayesian::BayesianOptions;
use chesscam_core::beam::{BeamOptions, BeamTracker, TrackedGame, TrackedMove};
use chesscam_core::board::{Board, Color, make_board_fen, parse_board_fen};
use chesscam_core::fit::{self, BoardFit, Roi};
use chesscam_core::game_board::{self, GameBoard};
use chesscam_core::play::{PlayOptions, PlayTracker, PlayWeights, TENSOR_NAMES};
use chesscam_core::position::{Move, Position, PositionError, Setup, make_fen, parse_fen};
use chesscam_core::session::{Detection, Event, GameChange, Session, SessionOptions, Step};
use chesscam_core::{game, model, pgn, read, san};
use wasm_bindgen::prelude::*;

fn throw(error: PositionError) -> JsValue {
    JsValue::from_str(&match error {
        PositionError::Fen(fen) => format!("fen:{}", fen.0),
        PositionError::Illegal(reason) => format!("illegal:{}", reason.name()),
    })
}

fn board_of(squares: &[i8]) -> Result<Board, JsValue> {
    let squares: [i8; 64] = squares.try_into().map_err(|_| JsValue::from_str("A board has 64 squares"))?;
    Ok(Board { squares })
}

fn turn_of(white: bool) -> Color {
    if white { Color::White } else { Color::Black }
}

fn setup_of(squares: &[i8], white: bool, castling: u8, ep: i32, halfmoves: f64, fullmoves: f64) -> Result<Setup, JsValue> {
    Ok(Setup {
        board: board_of(squares)?,
        turn: turn_of(white),
        castling,
        ep_square: (0..64).contains(&ep).then_some(ep as u8),
        halfmoves,
        fullmoves,
    })
}

fn square_or_none(square: Option<u8>) -> i32 {
    square.map_or(-1, i32::from)
}

#[wasm_bindgen]
pub struct WasmPosition(Position);

#[wasm_bindgen]
impl WasmPosition {
    #[wasm_bindgen(js_name = fromFen)]
    pub fn from_fen(fen: &str) -> Result<WasmPosition, JsValue> {
        Position::from_fen(fen).map(WasmPosition).map_err(throw)
    }

    #[wasm_bindgen(js_name = fromSetup)]
    pub fn from_setup(
        squares: &[i8],
        white: bool,
        castling: u8,
        ep: i32,
        halfmoves: f64,
        fullmoves: f64,
    ) -> Result<WasmPosition, JsValue> {
        let setup = setup_of(squares, white, castling, ep, halfmoves, fullmoves)?;
        Position::from_setup(&setup).map(WasmPosition).map_err(|reason| throw(PositionError::Illegal(reason)))
    }

    /// Why the setup is not a legal position, if it isn't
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

    pub fn copy(&self) -> WasmPosition {
        WasmPosition(self.0.clone())
    }

    pub fn fen(&self) -> String {
        self.0.fen()
    }

    pub fn key(&self) -> String {
        self.0.key()
    }

    pub fn squares(&self) -> Vec<i8> {
        self.0.board.squares.to_vec()
    }

    pub fn white(&self) -> bool {
        self.0.turn == Color::White
    }

    pub fn castling(&self) -> u8 {
        self.0.castling
    }

    pub fn ep(&self) -> i32 {
        square_or_none(self.0.ep_square)
    }

    pub fn halfmoves(&self) -> f64 {
        self.0.halfmoves
    }

    pub fn fullmoves(&self) -> f64 {
        self.0.fullmoves
    }

    #[wasm_bindgen(js_name = legalMoves)]
    pub fn legal_moves(&self) -> Vec<u32> {
        self.0.legal_moves().into_iter().map(Move::encode).collect()
    }

    #[wasm_bindgen(js_name = isLegal)]
    pub fn is_legal(&self, mv: u32) -> bool {
        self.0.is_legal(Move::decode(mv))
    }

    /// Plays a legal move; throws for any other
    pub fn play(&mut self, mv: u32) -> Result<(), JsValue> {
        let mv = Move::decode(mv);
        if !self.0.is_legal(mv) {
            return Err(JsValue::from_str(&format!("Illegal move: {}", san::make_uci(mv))));
        }
        self.0.play(mv);
        Ok(())
    }

    #[wasm_bindgen(js_name = isCheck)]
    pub fn is_check(&self) -> bool {
        self.0.is_check()
    }

    #[wasm_bindgen(js_name = isCheckmate)]
    pub fn is_checkmate(&self) -> bool {
        self.0.is_checkmate()
    }

    #[wasm_bindgen(js_name = isStalemate)]
    pub fn is_stalemate(&self) -> bool {
        self.0.is_stalemate()
    }

    #[wasm_bindgen(js_name = isInsufficientMaterial)]
    pub fn is_insufficient_material(&self) -> bool {
        self.0.is_insufficient_material()
    }

    /// -1 while the game goes on, 0 for a draw, 1 if White won, 2 if Black did
    pub fn outcome(&self) -> i32 {
        match self.0.outcome() {
            None => -1,
            Some(outcome) => match outcome.winner {
                None => 0,
                Some(Color::White) => 1,
                Some(Color::Black) => 2,
            },
        }
    }

    #[wasm_bindgen(js_name = legalEpSquare)]
    pub fn legal_ep_square(&self) -> i32 {
        square_or_none(self.0.legal_ep_square())
    }

    /// The SAN of a legal move; throws for any other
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
    pub fn parse_san(&self, text: &str) -> i32 {
        san::parse_san(&self.0, text).map_or(-1, |mv| mv.encode() as i32)
    }
}

/// A FEN's fields: the 64 squares, then turn (1 for White), castling, en passant square (-1 for none), halfmoves and
/// fullmoves
#[wasm_bindgen(js_name = parseFen)]
pub fn parse_fen_fields(fen: &str) -> Result<Vec<f64>, JsValue> {
    let setup = parse_fen(fen).map_err(|error| throw(PositionError::Fen(error)))?;
    let mut out: Vec<f64> = setup.board.squares.iter().map(|&p| p as f64).collect();
    out.extend([
        if setup.turn == Color::White { 1.0 } else { 0.0 },
        setup.castling as f64,
        square_or_none(setup.ep_square) as f64,
        setup.halfmoves,
        setup.fullmoves,
    ]);
    Ok(out)
}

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

#[wasm_bindgen(js_name = makeBoardFen)]
pub fn make_board_fen_of(squares: &[i8]) -> Result<String, JsValue> {
    Ok(make_board_fen(&board_of(squares)?))
}

#[wasm_bindgen(js_name = parseBoardFen)]
pub fn parse_board_fen_of(text: &str) -> Option<Vec<i8>> {
    parse_board_fen(text).map(|board| board.squares.to_vec())
}

/// The move, or -1 if the text isn't UCI
#[wasm_bindgen(js_name = parseUci)]
pub fn parse_uci(text: &str) -> i32 {
    san::parse_uci(text).map_or(-1, |mv| mv.encode() as i32)
}

#[wasm_bindgen(js_name = makeUci)]
pub fn make_uci(mv: u32) -> String {
    san::make_uci(Move::decode(mv))
}

#[wasm_bindgen(js_name = parseMoveText)]
pub fn parse_move_text(text: &str) -> Vec<String> {
    pgn::parse_move_text(text)
}

#[wasm_bindgen(js_name = makeClock)]
pub fn make_clock(seconds: f64) -> String {
    pgn::make_clock(seconds)
}

#[wasm_bindgen]
pub struct WasmGameBoard(GameBoard);

#[wasm_bindgen]
impl WasmGameBoard {
    #[wasm_bindgen(constructor)]
    pub fn new(start: &str) -> Result<WasmGameBoard, JsValue> {
        GameBoard::new(start).map(WasmGameBoard).map_err(throw)
    }

    /// The board for a start position and numbered SAN, skipping moves that are not legal
    #[wasm_bindgen(js_name = makeBoard)]
    pub fn make_board(moves: &str, start: &str) -> Result<WasmGameBoard, JsValue> {
        game_board::make_board(moves, start).map(WasmGameBoard).map_err(throw)
    }

    pub fn copy(&self) -> WasmGameBoard {
        WasmGameBoard(self.0.clone())
    }

    pub fn start(&self) -> String {
        self.0.start.clone()
    }

    pub fn fen(&self) -> String {
        self.0.fen()
    }

    #[wasm_bindgen(js_name = lastMove)]
    pub fn last_move(&self) -> String {
        self.0.last_move()
    }

    pub fn moves(&self) -> String {
        self.0.moves()
    }

    #[wasm_bindgen(js_name = historySans)]
    pub fn history_sans(&self) -> Vec<String> {
        self.0.history.iter().map(|entry| entry.san.clone()).collect()
    }

    #[wasm_bindgen(js_name = historyMoves)]
    pub fn history_moves(&self) -> Vec<u32> {
        self.0.history.iter().map(|entry| entry.mv.encode()).collect()
    }

    pub fn position(&self) -> WasmPosition {
        WasmPosition(self.0.position().clone())
    }

    /// The move played, or -1 if the SAN is not legal here
    #[wasm_bindgen(js_name = playSan)]
    pub fn play_san(&mut self, san: &str) -> i32 {
        self.0.play_san(san).map_or(-1, |mv| mv.encode() as i32)
    }

    #[wasm_bindgen(js_name = playUci)]
    pub fn play_uci(&mut self, uci: &str) -> i32 {
        self.0.play_uci(uci).map_or(-1, |mv| mv.encode() as i32)
    }

    pub fn undo(&mut self) {
        self.0.undo();
    }

    #[wasm_bindgen(js_name = moveText)]
    pub fn move_text(&self) -> String {
        self.0.move_text()
    }
}

#[wasm_bindgen(js_name = keptTimes)]
pub fn kept_times(start: &str, before: &str, times: &[f64], after: &str) -> Result<Vec<f64>, JsValue> {
    game::kept_times(start, before, times, after).map_err(throw)
}

/// `ago` has NaN where a move has no time
#[wasm_bindgen(js_name = updateTimes)]
pub fn update_times(
    start: &str,
    before: &str,
    times: &[f64],
    after: &str,
    elapsed: Option<f64>,
    ago: &[f64],
) -> Result<Vec<f64>, JsValue> {
    game::update_times(start, before, times, after, elapsed, ago).map_err(throw)
}

#[wasm_bindgen(js_name = makePgn)]
pub fn make_pgn(start: &str, moves: &str, times: &[f64], keys: Vec<String>, values: Vec<String>) -> Result<String, JsValue> {
    let headers: Vec<(String, String)> = keys.into_iter().zip(values).collect();
    game::make_pgn(start, moves, times, &headers).map_err(throw)
}

/// What a tracker shows: the game, and when each move was played in ms (NaN for none)
#[wasm_bindgen]
pub struct WasmTracked(TrackedMove);

#[wasm_bindgen]
impl WasmTracked {
    pub fn board(&self) -> WasmGameBoard {
        WasmGameBoard(self.0.board.clone())
    }

    pub fn times(&self) -> Vec<f64> {
        self.0.times.iter().map(|t| t.unwrap_or(f64::NAN)).collect()
    }
}

#[wasm_bindgen]
pub struct WasmBeamTracker(BeamTracker);

#[wasm_bindgen]
impl WasmBeamTracker {
    #[wasm_bindgen(constructor)]
    pub fn new(move_chance: f64, threshold: f64, flip_chance: f64, width: u32, margin: f64) -> WasmBeamTracker {
        WasmBeamTracker(BeamTracker::new(
            BayesianOptions { move_chance, threshold, flip_chance },
            BeamOptions { width: width as usize, margin },
        ))
    }

    /// `update` is a 64x13 frame in square order, and the game is the app's: its start position and moves
    pub fn update(&mut self, update: &[f64], now: f64, start: &str, moves: &str) -> Result<Option<WasmTracked>, JsValue> {
        Ok(self.0.update(update, now, TrackedGame { start, moves }).map_err(throw)?.map(WasmTracked))
    }

    #[wasm_bindgen(js_name = historyCount)]
    pub fn history_count(&self) -> usize {
        self.0.histories().len()
    }

    #[wasm_bindgen(js_name = historySans)]
    pub fn history_sans(&self, index: usize) -> Vec<String> {
        self.0.histories()[index].sans.clone()
    }

    #[wasm_bindgen(js_name = historyTimes)]
    pub fn history_times(&self, index: usize) -> Vec<f64> {
        self.0.histories()[index].times.clone()
    }

    #[wasm_bindgen(js_name = historyScore)]
    pub fn history_score(&self, index: usize) -> f64 {
        self.0.histories()[index].score
    }

    #[wasm_bindgen(js_name = historyGreedy)]
    pub fn history_greedy(&self, index: usize) -> Option<String> {
        self.0.histories()[index].greedy.clone()
    }

    #[wasm_bindgen(js_name = historyFen)]
    pub fn history_fen(&self, index: usize) -> String {
        self.0.histories()[index].position.fen()
    }
}

fn color_option(color: i32) -> Option<Color> {
    match color {
        0 => Some(Color::White),
        1 => Some(Color::Black),
        _ => None,
    }
}

#[wasm_bindgen]
pub struct WasmPlayTracker(PlayTracker);

#[wasm_bindgen]
impl WasmPlayTracker {
    /// `color` 0 for White, 1 for Black, -1 for whichever side is to move. The weights' tensors are concatenated in
    /// `data`, with each one's length in `lengths`, in tensorNames() order; with no lengths, the built-in weights.
    #[wasm_bindgen(constructor)]
    pub fn new(
        color: i32,
        tau: f64,
        hold: u32,
        use_dt: bool,
        data: &[f32],
        lengths: &[u32],
    ) -> Result<WasmPlayTracker, JsValue> {
        if lengths.is_empty() {
            let options = PlayOptions { color: color_option(color), tau, hold };
            return Ok(WasmPlayTracker(PlayTracker::new(PlayWeights::default_weights(), options)));
        }
        if lengths.len() != TENSOR_NAMES.len() {
            return Err(JsValue::from_str("The play weights need every tensor"));
        }
        let mut tensors = Vec::with_capacity(lengths.len());
        let mut offset = 0;
        for &length in lengths {
            let end = offset + length as usize;
            let tensor = data.get(offset..end).ok_or_else(|| JsValue::from_str("The play weights are too short"))?;
            tensors.push(tensor.to_vec());
            offset = end;
        }
        Ok(WasmPlayTracker(PlayTracker::new(
            PlayWeights { use_dt, tensors },
            PlayOptions { color: color_option(color), tau, hold },
        )))
    }

    #[wasm_bindgen(js_name = tensorNames)]
    pub fn tensor_names() -> Vec<String> {
        TENSOR_NAMES.iter().map(|name| name.to_string()).collect()
    }

    pub fn update(&mut self, update: &[f64], now: f64, start: &str, moves: &str) -> Result<Option<WasmTracked>, JsValue> {
        Ok(self.0.update(update, now, TrackedGame { start, moves }).map_err(throw)?.map(WasmTracked))
    }

    #[wasm_bindgen(js_name = setColor)]
    pub fn set_color(&mut self, color: i32) {
        self.0.set_color(color_option(color));
    }

    pub fn reset(&mut self) {
        self.0.reset();
    }
}

/// A fit as 10 numbers: the corners a8, h8, h1, a1 as x, y pairs, then inliers and sigma
fn fit_to_vec(fit: &BoardFit) -> Vec<f64> {
    let mut out: Vec<f64> = fit.corners.iter().flatten().copied().collect();
    out.push(fit.inliers as f64);
    out.push(fit.sigma);
    out
}

fn corners_of(values: &[f64]) -> [[f64; 2]; 4] {
    [[values[0], values[1]], [values[2], values[3]], [values[4], values[5]], [values[6], values[7]]]
}

fn fit_of(values: &[f64]) -> BoardFit {
    BoardFit { corners: corners_of(values), inliers: values[8] as u32, sigma: values[9] }
}

fn roi_to_vec(roi: Roi) -> Vec<f64> {
    vec![roi.x, roi.y, roi.width, roi.height]
}

#[wasm_bindgen(js_name = fitBoard)]
pub fn fit_board(positions: &[f32], x: f64, y: f64, width: f64, height: f64) -> Option<Vec<f64>> {
    fit::fit_board(positions, Roi { x, y, width, height }).map(|fit| fit_to_vec(&fit))
}

#[wasm_bindgen(js_name = goodFit)]
pub fn good_fit(fit: &[f64]) -> bool {
    fit::good_fit(Some(&fit_of(fit)))
}

#[wasm_bindgen]
pub fn convex(corners: &[f64]) -> bool {
    fit::convex(&corners_of(corners))
}

#[wasm_bindgen(js_name = boundingBox)]
pub fn bounding_box(corners: &[f64]) -> Vec<f64> {
    roi_to_vec(fit::bounding_box(&corners_of(corners)))
}

#[wasm_bindgen(js_name = boardDirection)]
pub fn board_direction(corners: &[f64]) -> Vec<f64> {
    fit::board_direction(&corners_of(corners)).to_vec()
}

#[wasm_bindgen]
pub fn project(h: &[f64], x: f64, y: f64) -> Vec<f64> {
    fit::project(&fit::matrix(h), [x, y]).to_vec()
}

#[wasm_bindgen(js_name = padBox)]
pub fn pad_box(x: f64, y: f64, width: f64, height: f64, pad: f64, top_width_pad: f64) -> Vec<f64> {
    roi_to_vec(autocrop::pad_box(Roi { x, y, width, height }, pad, top_width_pad))
}

/// The crop's padding (PAD, TOP_WIDTH_PAD) and how long a board may go unseen before it counts as lost (LOST_MS)
#[wasm_bindgen(js_name = cropSettings)]
pub fn crop_settings() -> Vec<f64> {
    vec![autocrop::PAD, autocrop::TOP_WIDTH_PAD, autocrop::LOST_MS]
}

#[wasm_bindgen]
pub struct WasmAutoCrop(AutoCrop);

#[wasm_bindgen]
impl WasmAutoCrop {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::new_without_default)]
    pub fn new() -> WasmAutoCrop {
        WasmAutoCrop(AutoCrop::new())
    }

    /// The crop as x, y, width, height, or nothing before a board is found
    pub fn roi(&self) -> Option<Vec<f64>> {
        self.0.roi.map(roi_to_vec)
    }

    pub fn reset(&mut self) {
        self.0.reset();
    }

    pub fn propose(&self, fit: Option<Box<[f64]>>, width: f64, height: f64) -> Option<Vec<f64>> {
        let fit = fit.map(|values| fit_of(&values));
        self.0.propose(fit.as_ref(), width, height).map(roi_to_vec)
    }

    pub fn update(&mut self, fit: Option<Box<[f64]>>, width: f64, height: f64, now: f64) -> bool {
        let fit = fit.map(|values| fit_of(&values));
        self.0.update(fit.as_ref(), width, height, now)
    }
}

#[wasm_bindgen(js_name = stateToBoard)]
pub fn state_to_board(state: &[f64]) -> Vec<i8> {
    read::state_to_board(state).squares.to_vec()
}

#[wasm_bindgen(js_name = kingSquares)]
pub fn king_squares(state: &[f64]) -> Vec<u32> {
    let (black, white) = read::king_squares(state);
    vec![black as u32, white as u32]
}

#[wasm_bindgen(js_name = toUpdate)]
pub fn to_update(probs: &[f32]) -> Vec<f64> {
    model::to_update(probs)
}

#[wasm_bindgen(js_name = toDirection)]
pub fn to_direction(centroids: &[f32], width: f64, height: f64) -> Vec<f64> {
    model::to_direction(centroids, width, height).to_vec()
}

#[wasm_bindgen(js_name = getOrientation)]
pub fn get_orientation(x: f64, y: f64) -> Vec<String> {
    model::get_orientation([x, y]).iter().map(|s| s.to_string()).collect()
}

fn roi_of(values: &[f64]) -> Roi {
    Roi { x: values[0], y: values[1], width: values[2], height: values[3] }
}

/// What became of a read: `kind` 0 dropped (stale or paused), 1 read again in `readAgain()`, 2 not finite, 3 taken.
/// A taken read says what changed, in the order to report it: the crop, the board's orientation, then the game.
#[wasm_bindgen]
pub struct WasmStep {
    kind: u8,
    read_again: Option<Roi>,
    roi: Option<Option<Roi>>,
    orientation: Option<[&'static str; 4]>,
    game: bool,
}

impl WasmStep {
    fn of(step: Step) -> WasmStep {
        let mut out = WasmStep { kind: 0, read_again: None, roi: None, orientation: None, game: false };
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
                        Event::Roi(roi) => out.roi = Some(roi),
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
impl WasmStep {
    pub fn kind(&self) -> u8 {
        self.kind
    }

    #[wasm_bindgen(js_name = readAgain)]
    pub fn read_again(&self) -> Option<Vec<f64>> {
        self.read_again.map(roi_to_vec)
    }

    #[wasm_bindgen(js_name = roiChanged)]
    pub fn roi_changed(&self) -> bool {
        self.roi.is_some()
    }

    /// The new crop, if it changed to one
    pub fn roi(&self) -> Option<Vec<f64>> {
        self.roi.flatten().map(roi_to_vec)
    }

    /// The board's corners, if its orientation changed
    pub fn orientation(&self) -> Option<Vec<String>> {
        self.orientation.map(|corners| corners.iter().map(|c| c.to_string()).collect())
    }

    #[wasm_bindgen(js_name = gameChanged)]
    pub fn game_changed(&self) -> bool {
        self.game
    }
}

/// The recorder's per-frame logic (chesscam_core::session); the page runs the loop and the model
#[wasm_bindgen]
pub struct WasmSession(Session);

fn detection_of(update: &[f64], direction: Option<Box<[f64]>>, fit: Option<Box<[f64]>>) -> Detection {
    Detection {
        update: update.to_vec(),
        direction: direction.map(|d| [d[0], d[1]]),
        fit: fit.map(|values| fit_of(&values)),
    }
}

#[wasm_bindgen]
impl WasmSession {
    /// `color` 0 for White, 1 for Black, -1 for whichever side is to move; `roi` x, y, width, height
    #[wasm_bindgen(constructor)]
    pub fn new(
        start: &str,
        timed: bool,
        play: bool,
        color: i32,
        locates: bool,
        roi: Option<Box<[f64]>>,
    ) -> Result<WasmSession, JsValue> {
        let options = SessionOptions {
            start: start.to_string(),
            timed,
            play,
            color: color_option(color),
            locates,
            roi: roi.map(|values| roi_of(&values)),
        };
        Session::new(options).map(WasmSession).map_err(throw)
    }

    pub fn start(&mut self) {
        self.0.start();
    }

    pub fn pause(&mut self) {
        self.0.pause();
    }

    pub fn playing(&self) -> bool {
        self.0.playing()
    }

    pub fn tick(&mut self, now: f64, rate: f64) {
        self.0.tick(now, rate);
    }

    /// The epoch, as a u32 so it crosses as a number
    pub fn epoch(&self) -> u32 {
        self.0.epoch() as u32
    }

    pub fn crop(&self) -> Option<Vec<f64>> {
        self.0.crop().map(roi_to_vec)
    }

    fn full_epoch(&self, epoch: u32) -> u64 {
        if epoch == self.0.epoch() as u32 { self.0.epoch() } else { u64::MAX }
    }

    /// A read: the 64x13 frame in square order, rank 8's direction (x, y) and the board's fit (as fitBoard gives it),
    /// if the model gave them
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
        let step = self.0.on_read(epoch, &detection_of(update, direction, fit), width, height).map_err(throw)?;
        Ok(WasmStep::of(step))
    }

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
        let step = self.0.on_reread(epoch, &detection_of(update, direction, fit), width, height).map_err(throw)?;
        Ok(WasmStep::of(step))
    }

    /// Looks for the board afresh; whether the crop was dropped (to report as null)
    #[wasm_bindgen(js_name = resetCrop)]
    pub fn reset_crop(&mut self) -> bool {
        !self.0.reset_crop().is_empty()
    }

    #[wasm_bindgen(js_name = setRoi)]
    pub fn set_roi(&mut self, roi: Option<Box<[f64]>>) -> bool {
        !self.0.set_roi(roi.map(|values| roi_of(&values))).is_empty()
    }

    #[wasm_bindgen(js_name = setColor)]
    pub fn set_color(&mut self, color: i32) {
        self.0.set_color(color_option(color));
    }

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

    pub fn reset(&mut self, start: Option<String>) -> Result<(), JsValue> {
        self.0.reset(start.as_deref()).map_err(throw)
    }

    pub fn pgn(&self, keys: Vec<String>, values: Vec<String>) -> Result<String, JsValue> {
        let headers: Vec<(String, String)> = keys.into_iter().zip(values).collect();
        self.0.pgn(&headers).map_err(throw)
    }

    #[wasm_bindgen(js_name = gameFen)]
    pub fn game_fen(&self) -> String {
        self.0.game().fen.clone()
    }

    #[wasm_bindgen(js_name = gameMoves)]
    pub fn game_moves(&self) -> String {
        self.0.game().moves.clone()
    }

    #[wasm_bindgen(js_name = gameStart)]
    pub fn game_start(&self) -> String {
        self.0.game().start.clone()
    }

    #[wasm_bindgen(js_name = gameLastMove)]
    pub fn game_last_move(&self) -> String {
        self.0.game().last_move.clone()
    }

    #[wasm_bindgen(js_name = gameFromOpponent)]
    pub fn game_from_opponent(&self) -> bool {
        self.0.game().from_opponent
    }

    #[wasm_bindgen(js_name = gameTimes)]
    pub fn game_times(&self) -> Vec<f64> {
        self.0.game().times.clone()
    }
}

/// Play mode's built-in weights, end to end in tensorNames() order, to check against PLAY_WEIGHTS
#[wasm_bindgen(js_name = defaultPlayWeights)]
pub fn default_play_weights() -> Vec<f32> {
    PlayWeights::default_weights().tensors.concat()
}
