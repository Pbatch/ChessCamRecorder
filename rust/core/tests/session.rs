//! The recorder's per-frame logic, frame by frame as a platform's loop drives it
#![expect(clippy::unwrap_used, reason = "the helpers fail the test on a bad fixture")]
#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "frame counts are small and whole"
)]

use chesscam_core::START_FEN;
use chesscam_core::board::Color;
use chesscam_core::fit::{BoardFit, Roi};
use chesscam_core::game::Game;
use chesscam_core::labels::{FRAME_LEN, NUM_LABELS, labels_of};
use chesscam_core::model::Orientation;
use chesscam_core::play::{PlayWeights, TENSOR_NAMES};
use chesscam_core::position::parse_fen;
use chesscam_core::session::{Detection, Event, GameChange, Session, SessionOptions, Step};

const AFTER_E4: &str = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
const AFTER_E4_E5: &str = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2";
const SURE: f64 = 0.999;

fn one_hot(fen: &str) -> Vec<f64> {
    let board = parse_fen(fen).unwrap().board;
    let labels = labels_of(&board);
    let mut state = vec![(1.0 - SURE) / (NUM_LABELS as f64 - 1.0); FRAME_LEN];
    for square in 0..64 {
        state[square * NUM_LABELS + labels[square] as usize] = SURE;
    }
    state
}

fn read(fen: &str, fit: Option<BoardFit>) -> Detection {
    Detection { update: one_hot(fen), direction: None, fit }
}

// A board seen square on, upright, in a 1280x720 video
fn fit(x: f64, y: f64, size: f64, sigma: f64) -> BoardFit {
    BoardFit { corners: [[x, y], [x + size, y], [x + size, y + size], [x, y + size]], inliers: 64, sigma }
}

fn given_roi() -> SessionOptions {
    SessionOptions {
        locates: false,
        roi: Some(Roi { x: 0.0, y: 0.0, width: 640.0, height: 640.0 }),
        ..Default::default()
    }
}

// Plays `fen` for `seconds` at 4 frames a second, returning the games shown
fn run(session: &mut Session, clock: &mut f64, fen: &str, seconds: f64) -> Vec<Game> {
    let mut games = Vec::new();
    for _ in 0..(seconds * 4.0) as usize {
        *clock += 250.0;
        session.tick(*clock, 1.0);
        let step = session.on_read(session.epoch(), &read(fen, None), 1280.0, 720.0);
        if let Step::Read(events) = step {
            for event in events {
                if let Event::Update(game) = event {
                    games.push(game);
                }
            }
        }
    }
    games
}

#[test]
fn records_moves_and_times_them_on_the_play_clock() {
    let mut session = Session::new(&given_roi()).unwrap();
    let mut clock = 0.0;
    session.tick(clock, 1.0);
    session.start();
    run(&mut session, &mut clock, START_FEN, 2.0);
    let games = run(&mut session, &mut clock, AFTER_E4, 3.0);
    assert_eq!(games.last().unwrap().moves, "1. e4");
    run(&mut session, &mut clock, AFTER_E4_E5, 3.0);
    let game = session.game();
    assert_eq!(game.moves, "1. e4 e5");
    assert_eq!(game.last_move, "e7e5");
    assert_eq!(game.times.len(), 2);
    assert!(game.times[0] >= 2000.0 && game.times[0] < 3000.0, "{:?}", game.times);
    assert!(session.pgn(&[]).contains("1. e4 { [%emt 0:00:02] } e5"));
}

#[test]
fn ignores_reads_while_paused_and_stops_the_clock() {
    let mut session = Session::new(&given_roi()).unwrap();
    let mut clock = 0.0;
    assert_eq!(run(&mut session, &mut clock, AFTER_E4, 3.0), [] as [chesscam_core::game::Game; 0]);
    assert_eq!(session.clock(), 0.0);
    session.start();
    session.tick(clock, 1.0);
    run(&mut session, &mut clock, START_FEN, 1.0);
    let before = session.clock();
    session.pause();
    clock += 10_000.0;
    session.tick(clock, 1.0);
    session.start();
    session.tick(clock, 1.0);
    assert_eq!(session.clock(), before);
}

#[test]
fn finds_the_board_reading_a_proposed_crop_again() {
    let mut session = Session::new(&SessionOptions::default()).unwrap();
    session.start();
    assert_eq!(session.crop(), None);
    // A small board, fitted roughly from the whole frame, proposes a crop
    let epoch = session.epoch();
    let step = session.on_read(epoch, &read(START_FEN, Some(fit(500.0, 300.0, 200.0, 1.2))), 1280.0, 720.0);
    let Step::ReadAgain(crop) = step else { panic!("{step:?}") };
    // whose read fits it well: the crop is set, and no move is read from it yet
    let step = session.on_reread(epoch, &read(START_FEN, Some(fit(500.0, 300.0, 200.0, 0.1))), 1280.0, 720.0);
    let Step::Read(events) = step else { panic!("{step:?}") };
    assert!(matches!(events[0], Event::Roi(Some(_))));
    assert_eq!(events[1], Event::Orientation(Orientation::Up));
    assert!(session.crop().unwrap().width > crop.width * 0.5);
    // Looking afresh drops reads made before
    assert_eq!(session.set_roi(None), vec![Event::Roi(None)]);
    assert_eq!(session.on_read(epoch, &read(START_FEN, None), 1280.0, 720.0), Step::Ignored);
}

#[test]
fn skips_a_frame_that_is_not_finite() {
    let mut session = Session::new(&given_roi()).unwrap();
    session.start();
    let mut detection = read(START_FEN, None);
    detection.update[5] = f64::NAN;
    assert_eq!(session.on_read(0, &detection, 1280.0, 720.0), Step::NonFinite);
}

#[test]
fn keeps_the_times_of_moves_a_set_game_still_has() {
    let mut session = Session::new(&given_roi()).unwrap();
    let mut clock = 0.0;
    session.start();
    session.tick(clock, 1.0);
    run(&mut session, &mut clock, START_FEN, 2.0);
    run(&mut session, &mut clock, AFTER_E4, 3.0);
    run(&mut session, &mut clock, AFTER_E4_E5, 3.0);
    let times = session.game().times;
    session.set_game(GameChange { moves: "1. e4".to_string(), ..Default::default() }).unwrap();
    assert_eq!(session.game().times, times[..1]);
    session.set_game(GameChange { moves: "1. e4 c5".to_string(), from_opponent: true, ..Default::default() }).unwrap();
    assert!(session.game().from_opponent);
    assert_eq!(session.game().times, times[..1]);
    session.reset(None).unwrap();
    assert_eq!(session.game(), Game::new(START_FEN));
}

#[test]
fn builds_in_play_modes_weights() {
    let weights = PlayWeights::default_weights();
    assert_eq!(weights.tensors.len(), TENSOR_NAMES.len());
    assert_eq!(weights.tensors.iter().map(Vec::len).sum::<usize>(), 5357);
}

#[test]
fn plays_the_users_move_then_waits_for_the_opponents() {
    let options = SessionOptions { play: true, color: Some(Color::White), ..given_roi() };
    let mut session = Session::new(&options).unwrap();
    let mut clock = 0.0;
    session.start();
    session.tick(clock, 1.0);
    run(&mut session, &mut clock, START_FEN, 2.0);
    let games = run(&mut session, &mut clock, AFTER_E4, 3.0);
    assert_eq!(games.iter().map(|g| g.moves.as_str()).collect::<Vec<_>>(), ["1. e4"]);
    // Black's move is the online opponent's to send, not the board's to read
    assert_eq!(run(&mut session, &mut clock, AFTER_E4_E5, 3.0), [] as [Game; 0]);
    session.set_game(GameChange { moves: "1. e4 e5".to_string(), from_opponent: true, ..Default::default() }).unwrap();
    let after_nf3 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2";
    let games = run(&mut session, &mut clock, after_nf3, 3.0);
    assert_eq!(games.last().map(|g| g.moves.as_str()), Some("1. e4 e5 2. Nf3"));
}
