//! Reading a position off the board: the most likely board for a frame, with exactly one king per side.

use crate::board::{Board, Role};
use crate::labels::{BLACK_KING, EMPTY, NUM_LABELS, WHITE_KING, label_to_piece};

/// The two squares the model rates highest for the label, best first
fn top_two_squares(state: &[f64], label: usize) -> (usize, usize) {
    let at = |square: usize| state[square * NUM_LABELS + label];
    let mut first: Option<usize> = None;
    let mut second: Option<usize> = None;
    for i in 0..64 {
        if first.is_none_or(|f| at(i) > at(f)) {
            second = first;
            first = Some(i);
        } else if second.is_none_or(|s| at(i) > at(s)) {
            second = Some(i);
        }
    }
    (first.unwrap_or(0), second.unwrap_or(0))
}

/// King squares (black, white) with the highest combined score. Only a shared best square needs a runner-up, so the
/// best pair always uses each king's best or second best square.
#[must_use]
pub fn king_squares(state: &[f64]) -> (usize, usize) {
    let black_king = usize::from(BLACK_KING);
    let white_king = usize::from(WHITE_KING);
    let at = |square: usize, label: usize| state[square * NUM_LABELS + label];
    let (black1, black2) = top_two_squares(state, black_king);
    let (white1, white2) = top_two_squares(state, white_king);
    if black1 != white1 {
        return (black1, white1);
    }
    let black_moves = at(black2, black_king) + at(white1, white_king);
    let white_moves = at(black1, black_king) + at(white2, white_king);
    if black_moves > white_moves { (black2, white1) } else { (black1, white2) }
}

/// A 64x13 state in square order -> the most likely board, with exactly one king per side
#[must_use]
#[expect(clippy::cast_possible_truncation, reason = "squares are below 64 and labels below 13")]
pub fn state_to_board(state: &[f64]) -> Board {
    let mut board = Board::empty();
    let (black_king, white_king) = (BLACK_KING, WHITE_KING);
    let (black_square, white_square) = king_squares(state);
    let (role, color) = label_to_piece(black_king);
    board.set(black_square as u8, role, color);
    let (role, color) = label_to_piece(white_king);
    board.set(white_square as u8, role, color);

    for i in 0..64u8 {
        if board.has(i) {
            continue;
        }
        let back_rank = !(8..56).contains(&i);
        // A piece is only placed if the model rates it above an empty square
        let row = &state[i as usize * NUM_LABELS..(i as usize + 1) * NUM_LABELS];
        let mut best: Option<u8> = None;
        let mut best_score = row[EMPTY as usize];
        for label in 0..NUM_LABELS as u8 {
            if label == EMPTY || label == black_king || label == white_king {
                continue;
            }
            if back_rank && label_to_piece(label).0 == Role::Pawn {
                continue;
            }
            let score = row[label as usize];
            if score > best_score {
                best = Some(label);
                best_score = score;
            }
        }
        if let Some(label) = best {
            let (role, color) = label_to_piece(label);
            board.set(i, role, color);
        }
    }
    board
}
