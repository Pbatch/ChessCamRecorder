//! The Bayesian tracker on frames that are sure of each square, as src/vision/bayesianTracker.test.ts had them
#![expect(clippy::unwrap_used, reason = "the helpers fail the test on a bad fixture")]
#![expect(clippy::cast_precision_loss, reason = "frame counts are small")]

use std::sync::Arc;

use chesscam_core::START_FEN;
use chesscam_core::bayesian::{BayesianTracker, DEFAULT_BAYESIAN_OPTIONS, TrackerGame, TrackerMove};
use chesscam_core::board::parse_square;
use chesscam_core::game_board::{GameBoard, make_board};
use chesscam_core::labels::{EMPTY, FRAME_LEN, NUM_LABELS, code_to_label, letter_to_label};
use chesscam_core::moves::{MovesPair, get_moves_pairs};
use chesscam_core::position::{Position, parse_fen};

const AFTER_E4: &str = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1";
const AFTER_E4_E5: &str = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2";
const AFTER_C4: &str = "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1";
const AFTER_D4_D5: &str = "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2";

// Like the real model, never certain
const SURE: f64 = 0.999;
const UNSURE: f64 = (1.0 - SURE) / (NUM_LABELS as f64 - 1.0);

fn one_hot(fen: &str) -> Vec<f64> {
    let board = parse_fen(fen).unwrap().board;
    let mut state = vec![UNSURE; FRAME_LEN];
    for square in 0..64 {
        state[square * NUM_LABELS + code_to_label(board.squares[square]) as usize] = SURE;
    }
    state
}

fn sq(name: &str) -> usize {
    parse_square(name).unwrap() as usize
}

fn set_row(state: &mut [f64], square: usize, values: &[(u8, f64)]) {
    for label in 0..NUM_LABELS {
        state[square * NUM_LABELS + label] = 0.0;
    }
    for &(label, value) in values {
        state[square * NUM_LABELS + label as usize] = value;
    }
}

/// The game as the tracker follows it: the board and the moves and replies from its position
struct Followed {
    board: GameBoard,
    pairs: Arc<Vec<MovesPair>>,
}

impl Followed {
    fn new(moves: &str, start: &str) -> Self {
        let board = make_board(moves, start).unwrap();
        let pairs = Arc::new(get_moves_pairs(board.position()));
        Self { board, pairs }
    }

    fn update(&self, tracker: &mut BayesianTracker, frame: &[f64], now: f64) -> Option<TrackerMove> {
        tracker.update(frame, now, TrackerGame { moves_pairs: &self.pairs, position: self.board.position() })
    }

    fn play(&mut self, san: &str) {
        self.board.play_san(san);
        self.pairs = Arc::new(get_moves_pairs(self.board.position()));
    }
}

/// Runs a tracker over frames of each FEN in turn, playing its moves as the app would. Returns the moves shown at the
/// end, with when each was first shown, in seconds.
fn track(fps: f64, scenes: &[(&str, usize)]) -> Vec<(String, f64)> {
    let mut tracker = BayesianTracker::new(DEFAULT_BAYESIAN_OPTIONS);
    let mut game = Followed::new("", START_FEN);
    let mut shown: Vec<(String, f64)> = Vec::new();
    let frames: Vec<&str> = scenes.iter().flat_map(|&(fen, count)| std::iter::repeat_n(fen, count)).collect();
    for (i, fen) in frames.into_iter().enumerate() {
        let time = i as f64 / fps;
        let Some(mv) = game.update(&mut tracker, &one_hot(fen), 1000.0 * time) else { continue };
        let mut sans: Vec<String> = game.board.history.iter().map(|e| e.san.clone()).collect();
        let (san, greedy) = match &mv {
            TrackerMove::Played(san) => (Some(san.clone()), false),
            TrackerMove::Greedy(san) => (san.clone(), true),
        };
        sans.extend(san.clone());
        // Moves shown before keep their times, up to the first that changed
        let kept = sans.iter().enumerate().position(|(k, s)| shown.get(k).map(|(x, _)| x) != Some(s));
        shown = sans
            .iter()
            .enumerate()
            .map(|(k, s)| if kept.is_none_or(|kept| k < kept) { shown[k].clone() } else { (s.clone(), time) })
            .collect();
        if !greedy {
            game.play(&san.unwrap());
        }
    }
    shown
}

fn sans(scenes: &[(&str, usize)]) -> Vec<String> {
    track(4.0, scenes).into_iter().map(|(san, _)| san).collect()
}

#[test]
fn plays_nothing_while_the_board_stays_at_the_start() {
    assert_eq!(sans(&[(START_FEN, 20)]), [] as [std::string::String; 0]);
}

#[test]
fn plays_a_clear_move_within_about_a_second() {
    let moves = track(4.0, &[(START_FEN, 4), (AFTER_E4, 12)]);
    assert_eq!(moves.iter().map(|m| m.0.as_str()).collect::<Vec<_>>(), ["e4"]);
    assert!(moves[0].1 <= 2.0);
}

#[test]
fn plays_a_clear_move_about_as_soon_at_2_frames_a_second() {
    let at4 = track(4.0, &[(START_FEN, 4), (AFTER_E4, 12)]);
    let at2 = track(2.0, &[(START_FEN, 2), (AFTER_E4, 6)]);
    assert_eq!(at2.iter().map(|m| m.0.as_str()).collect::<Vec<_>>(), ["e4"]);
    assert!((at2[0].1 - at4[0].1).abs() <= 0.5);
}

#[test]
fn plays_a_move_and_its_reply() {
    assert_eq!(sans(&[(START_FEN, 4), (AFTER_E4, 12), (AFTER_E4_E5, 12)]), ["e4", "e5"]);
    assert_eq!(sans(&[(START_FEN, 4), (AFTER_E4_E5, 12)]), ["e4", "e5"]);
}

#[test]
fn replaces_a_move_that_is_put_down_and_taken_back() {
    assert_eq!(sans(&[(START_FEN, 4), (AFTER_C4, 12), (START_FEN, 16), (AFTER_D4_D5, 20)]), ["d4", "d5"]);
}

#[test]
fn retracts_a_provisional_move_when_the_board_returns_to_the_start() {
    assert_eq!(sans(&[(START_FEN, 4), (AFTER_C4, 12), (START_FEN, 20)]), [] as [std::string::String; 0]);
}

#[test]
fn never_plays_a_move_for_good_from_a_single_frame_of_another_position() {
    let mut tracker = BayesianTracker::new(DEFAULT_BAYESIAN_OPTIONS);
    let game = Followed::new("", START_FEN);
    let frames =
        [(START_FEN, 4), (AFTER_E4_E5, 1), (START_FEN, 12)].iter().flat_map(|&(f, n)| std::iter::repeat_n(f, n));
    for (i, fen) in frames.enumerate() {
        if let Some(mv) = game.update(&mut tracker, &one_hot(fen), 250.0 * i as f64) {
            assert!(matches!(mv, TrackerMove::Greedy(_)));
        }
    }
}

/// The moves the tracker returns over 40 frames of a FEN, from the start position
fn returned(fen: &str) -> Vec<TrackerMove> {
    let mut tracker = BayesianTracker::new(DEFAULT_BAYESIAN_OPTIONS);
    let game = Followed::new("", START_FEN);
    (0..40).filter_map(|i| game.update(&mut tracker, &one_hot(fen), 250.0 * f64::from(i))).collect()
}

#[test]
fn shows_a_move_provisionally_until_its_reply_is_seen() {
    assert_eq!(returned(AFTER_E4), [TrackerMove::Greedy(Some("e4".into()))]);
    assert_eq!(returned(AFTER_E4_E5), [TrackerMove::Greedy(Some("e4".into())), TrackerMove::Played("e4".into())]);
}

#[test]
fn does_not_play_a_move_whose_destination_the_frames_dont_show() {
    let mut frame = one_hot(START_FEN);
    let pawn = letter_to_label('P').unwrap();
    set_row(&mut frame, sq("e2"), &[(EMPTY, 1.0)]);
    for square in [sq("e3"), sq("e4")] {
        set_row(&mut frame, square, &[(EMPTY, 0.5), (pawn, 0.5)]);
    }
    let mut tracker = BayesianTracker::new(DEFAULT_BAYESIAN_OPTIONS);
    let game = Followed::new("", START_FEN);
    for i in 0..40 {
        assert_eq!(game.update(&mut tracker, &frame, 250.0 * f64::from(i)), None);
    }
}

/// A frame as the model gives it when it reads the board turned half way round
fn turned(fen: &str) -> Vec<f64> {
    let state = one_hot(fen);
    let mut out = vec![0.0; FRAME_LEN];
    for square in 0..64 {
        out[square * NUM_LABELS..(square + 1) * NUM_LABELS]
            .copy_from_slice(&state[(63 - square) * NUM_LABELS..(64 - square) * NUM_LABELS]);
    }
    out
}

#[test]
fn ignores_frames_read_turned_round() {
    let fen = "7k/8/8/8/3K4/8/8/8 w - - 0 1";
    let game = Followed::new("", fen);
    let mut tracker = BayesianTracker::new(DEFAULT_BAYESIAN_OPTIONS);
    for i in 0..40 {
        assert_eq!(game.update(&mut tracker, &turned(fen), 250.0 * f64::from(i)), None);
    }
}

#[test]
fn plays_a_move_among_frames_read_turned_round() {
    let game = Followed::new("", START_FEN);
    let mut tracker = BayesianTracker::new(DEFAULT_BAYESIAN_OPTIONS);
    let moves: Vec<TrackerMove> = (0..40)
        .filter_map(|i| {
            let frame = if i % 3 == 0 { one_hot(AFTER_E4) } else { turned(AFTER_E4) };
            game.update(&mut tracker, &frame, 250.0 * f64::from(i))
        })
        .collect();
    assert_eq!(moves, [TrackerMove::Greedy(Some("e4".into()))]);
}

#[test]
fn plays_a_promotion_as_a_queen_when_the_frames_cant_tell_which_piece() {
    let before = "r5k1/4P3/8/8/8/8/8/7K w - - 0 1";
    let after = "4r1k1/8/8/8/8/8/8/7K w - - 0 2";
    let mut promoted = one_hot("r3Q1k1/8/8/8/8/8/8/7K b - - 0 1");
    let quarter: Vec<(u8, f64)> = ['Q', 'R', 'B', 'N'].iter().map(|&l| (letter_to_label(l).unwrap(), 0.25)).collect();
    set_row(&mut promoted, sq("e8"), &quarter);
    let frame = |i: usize| {
        if i < 8 {
            one_hot(before)
        } else if i < 16 {
            promoted.clone()
        } else {
            one_hot(after)
        }
    };
    let mut game = Followed::new("", before);
    let mut tracker = BayesianTracker::new(DEFAULT_BAYESIAN_OPTIONS);
    let mut played: Vec<String> = Vec::new();
    let mut shown: Option<String> = None;
    for i in 0..48 {
        match game.update(&mut tracker, &frame(i), 250.0 * i as f64) {
            Some(TrackerMove::Greedy(san)) => shown = san,
            Some(TrackerMove::Played(san)) => {
                game.play(&san);
                played.push(san);
            }
            None => {}
        }
    }
    assert_eq!(played, ["e8=Q+"]);
    assert_eq!(shown.as_deref(), Some("Rxe8"));
}

#[test]
fn plays_checkmate_for_good_without_waiting_for_a_reply() {
    let before = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2";
    let mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3";
    let cleared = "rnb1kbnr/pppp1ppp/8/4p1q1/6P1/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3";
    let mut game = Followed::new("", before);
    let mut tracker = BayesianTracker::new(DEFAULT_BAYESIAN_OPTIONS);
    let mut moves: Vec<TrackerMove> = Vec::new();
    for i in 0..48 {
        let fen = if i < 8 {
            before
        } else if i < 24 {
            mate
        } else {
            cleared
        };
        let Some(mv) = game.update(&mut tracker, &one_hot(fen), 250.0 * f64::from(i)) else { continue };
        if let TrackerMove::Played(san) = &mv {
            game = Followed::new(san, before);
        }
        moves.push(mv);
    }
    assert_eq!(moves, [TrackerMove::Played("Qh4#".into())]);
}

#[test]
fn takes_uncertain_frames_as_no_evidence() {
    let uniform = vec![1.0 / NUM_LABELS as f64; FRAME_LEN];
    let game = Followed::new("", START_FEN);
    let mut tracker = BayesianTracker::new(DEFAULT_BAYESIAN_OPTIONS);
    for i in 0..40 {
        assert_eq!(game.update(&mut tracker, &uniform, 250.0 * f64::from(i)), None);
    }
}

#[test]
fn position_keys_ignore_move_counters() {
    let a = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq - 1 1").unwrap();
    let b = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq - 7 9").unwrap();
    assert_eq!(a.key(), b.key());
}
