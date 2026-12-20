//! The model's labels for a square: black pieces, white pieces, then the empty square, each in its own order.

use crate::board::{Board, Piece};

/// The labels' letters, in label order: b, k, n, p, q, r, B, K, N, P, Q, R, .
const LETTERS: &[u8; NUM_LABELS] = b"bknpqrBKNPQR.";
/// How many labels there are
pub const NUM_LABELS: usize = 13;
/// The label of an empty square
pub const EMPTY: u8 = label_of(b'.');
/// The label of the black king
pub const BLACK_KING: u8 = label_of(b'k');
/// The label of the white king
pub const WHITE_KING: u8 = label_of(b'K');
/// A 64x13 frame of the model's probabilities, in square order (a1..h8), one row per square
pub const FRAME_LEN: usize = 64 * NUM_LABELS;

/// The label of a square holding `piece`, EMPTY for none
#[must_use]
pub const fn label(piece: Option<Piece>) -> u8 {
    match piece {
        None => EMPTY,
        Some(piece) => label_of(piece.letter() as u8),
    }
}

/// The piece a label shows, None for EMPTY
#[must_use]
pub const fn piece(label: u8) -> Option<Piece> {
    if label as usize >= LETTERS.len() { None } else { Piece::from_letter(LETTERS[label as usize] as char) }
}

/// Each square's label
#[must_use]
pub fn labels_of(board: &Board) -> [u8; 64] {
    let mut out = [EMPTY; 64];
    for (square, piece) in board.squares() {
        out[square.index()] = label(piece);
    }
    out
}

/// The label of one of a FEN's piece letters, or of '.' for an empty square
#[must_use]
pub fn letter_to_label(letter: char) -> Option<u8> {
    let byte = u8::try_from(letter).ok()?;
    LETTERS.contains(&byte).then(|| label_of(byte))
}

/// The label of a letter in LETTERS
pub(crate) const fn label_of(letter: u8) -> u8 {
    let mut i = 0;
    while i < NUM_LABELS - 1 && LETTERS[i] != letter {
        i += 1;
    }
    #[expect(clippy::cast_possible_truncation, reason = "there are 13 labels")]
    let label = i as u8;
    label
}
