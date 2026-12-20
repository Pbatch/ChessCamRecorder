//! The model's labels for a square, as the trackers number them: black pieces, white pieces, then the empty square.

use crate::board::{Color, Role, code, color_of, role_of};

/// b, k, n, p, q, r, B, K, N, P, Q, R, .
pub const NUM_LABELS: usize = 13;
pub const EMPTY: u8 = 12;
/// The role of each label, modulo 6
const LABEL_ROLES: [Role; 6] = [Role::Bishop, Role::King, Role::Knight, Role::Pawn, Role::Queen, Role::Rook];
/// A 64x13 frame of the model's probabilities, in square order (a1..h8), one row per square
pub const FRAME_LEN: usize = 64 * NUM_LABELS;

pub fn piece_to_label(role: Role, color: Color) -> u8 {
    let offset = LABEL_ROLES.iter().position(|&r| r == role).unwrap_or(0) as u8;
    if color == Color::White { 6 + offset } else { offset }
}

pub fn label_to_piece(label: u8) -> (Role, Color) {
    (LABEL_ROLES[(label % 6) as usize], if label > 5 { Color::White } else { Color::Black })
}

/// The label of a piece code, EMPTY for 0
pub fn code_to_label(piece: i8) -> u8 {
    if piece == 0 { EMPTY } else { piece_to_label(role_of(piece), color_of(piece)) }
}

pub fn label_to_code(label: u8) -> i8 {
    if label == EMPTY {
        0
    } else {
        let (role, color) = label_to_piece(label);
        code(role, color)
    }
}

/// Each square's label in a position's board
pub fn labels_of(squares: &[i8; 64]) -> [u8; 64] {
    let mut out = [EMPTY; 64];
    for (square, &piece) in squares.iter().enumerate() {
        out[square] = code_to_label(piece);
    }
    out
}

/// The label of one of a FEN's piece letters, or of '.' for an empty square
pub fn letter_to_label(letter: char) -> Option<u8> {
    "bknpqrBKNPQR.".chars().position(|l| l == letter).map(|i| i as u8)
}
