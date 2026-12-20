//! The model's labels for a square, as the trackers number them: black pieces, white pieces, then the empty square.

use crate::board::{Color, Role, code, color_of, role_of};

/// The labels' letters, in label order
const LETTERS: &[u8; NUM_LABELS] = b"bknpqrBKNPQR.";
/// b, k, n, p, q, r, B, K, N, P, Q, R, .
pub const NUM_LABELS: usize = 13;
/// The label of an empty square
pub const EMPTY: u8 = label_of(b'.');
/// The label of the black king
pub const BLACK_KING: u8 = label_of(b'k');
/// The label of the white king
pub const WHITE_KING: u8 = label_of(b'K');
/// The role of each label, modulo 6
const LABEL_ROLES: [Role; 6] = [Role::Bishop, Role::King, Role::Knight, Role::Pawn, Role::Queen, Role::Rook];
/// A 64x13 frame of the model's probabilities, in square order (a1..h8), one row per square
pub const FRAME_LEN: usize = 64 * NUM_LABELS;

/// The label of a piece
#[must_use]
pub fn piece_to_label(role: Role, color: Color) -> u8 {
    let offset = label_at(LABEL_ROLES.iter().position(|&r| r == role).unwrap_or(0));
    if color == Color::White { 6 + offset } else { offset }
}

/// The piece of a label other than EMPTY
#[must_use]
pub const fn label_to_piece(label: u8) -> (Role, Color) {
    (LABEL_ROLES[(label % 6) as usize], if label > 5 { Color::White } else { Color::Black })
}

/// The label of a piece code, EMPTY for 0
#[must_use]
pub fn code_to_label(piece: i8) -> u8 {
    if piece == 0 { EMPTY } else { piece_to_label(role_of(piece), color_of(piece)) }
}

/// The piece code of a label, 0 for EMPTY
#[must_use]
pub const fn label_to_code(label: u8) -> i8 {
    if label == EMPTY {
        0
    } else {
        let (role, color) = label_to_piece(label);
        code(role, color)
    }
}

/// Each square's label in a position's board
#[must_use]
pub fn labels_of(squares: &[i8; 64]) -> [u8; 64] {
    let mut out = [EMPTY; 64];
    for (square, &piece) in squares.iter().enumerate() {
        out[square] = code_to_label(piece);
    }
    out
}

/// The label of one of a FEN's piece letters, or of '.' for an empty square
#[must_use]
pub fn letter_to_label(letter: char) -> Option<u8> {
    let byte = u8::try_from(letter).ok()?;
    (0..LETTERS.len()).find(|&i| LETTERS[i] == byte).map(label_at)
}

/// The label of a letter in LETTERS, at compile time
pub(crate) const fn label_of(letter: u8) -> u8 {
    let mut i = 0;
    while LETTERS[i] != letter {
        i += 1;
    }
    label_at(i)
}

#[expect(clippy::cast_possible_truncation, reason = "there are 13 labels")]
const fn label_at(i: usize) -> u8 {
    i as u8
}
