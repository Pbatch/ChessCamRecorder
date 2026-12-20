//! Reading a position off the board: the most likely board for a frame, with exactly one king per side.

use crate::board::{Board, Role, Square};
use crate::labels::{BLACK_KING, EMPTY, NUM_LABELS, WHITE_KING, piece};

/// The two squares the model rates highest for the label, best first
fn top_two_squares(state: &[f64], label: u8) -> (Square, Square) {
    let at = |square: Square| state[square.index() * NUM_LABELS + label as usize];
    let mut first: Option<Square> = None;
    let mut second: Option<Square> = None;
    for square in Square::all() {
        if first.is_none_or(|f| at(square) > at(f)) {
            second = first;
            first = Some(square);
        } else if second.is_none_or(|s| at(square) > at(s)) {
            second = Some(square);
        }
    }
    let a1 = Square::at(0, 0);
    (first.unwrap_or(a1), second.unwrap_or(a1))
}

/// King squares (black, white) with the highest combined score. Only a shared best square needs a runner-up, so the
/// best pair always uses each king's best or second best square.
#[must_use]
pub fn king_squares(state: &[f64]) -> (Square, Square) {
    let at = |square: Square, label: u8| state[square.index() * NUM_LABELS + label as usize];
    let (black1, black2) = top_two_squares(state, BLACK_KING);
    let (white1, white2) = top_two_squares(state, WHITE_KING);
    if black1 != white1 {
        return (black1, white1);
    }
    let black_moves = at(black2, BLACK_KING) + at(white1, WHITE_KING);
    let white_moves = at(black1, BLACK_KING) + at(white2, WHITE_KING);
    if black_moves > white_moves { (black2, white1) } else { (black1, white2) }
}

/// A 64x13 state in square order -> the most likely board, with exactly one king per side
#[must_use]
pub fn state_to_board(state: &[f64]) -> Board {
    let mut board = Board::empty();
    let (black_square, white_square) = king_squares(state);
    board.set(black_square, piece(BLACK_KING));
    board.set(white_square, piece(WHITE_KING));
    for square in Square::all() {
        if board.get(square).is_some() {
            continue;
        }
        let back_rank = square.rank() == 0 || square.rank() == 7;
        // A piece is only placed if the model rates it above an empty square
        let row = &state[square.index() * NUM_LABELS..(square.index() + 1) * NUM_LABELS];
        let mut best = EMPTY;
        for label in (0..).take(NUM_LABELS) {
            let fits = piece(label).is_some_and(|p| p.role != Role::King && !(back_rank && p.role == Role::Pawn));
            if fits && row[label as usize] > row[best as usize] {
                best = label;
            }
        }
        board.set(square, piece(best));
    }
    board
}
