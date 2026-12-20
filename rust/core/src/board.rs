//! Squares, pieces and the board.

use std::fmt;

/// A square, a1 to h8, numbered 0 (a1) to 63 (h8): a1, b1, ..., h1, a2, ..., h8
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Square(u8);

impl Square {
    /// The square with this number, 0 (a1) to 63 (h8)
    #[must_use]
    pub const fn new(index: u8) -> Option<Self> {
        if index < 64 { Some(Self(index)) } else { None }
    }

    /// The square on a file (0 for a to 7 for h) and a rank (0 for 1 to 7 for 8), both below 8
    #[must_use]
    pub const fn at(file: u8, rank: u8) -> Self {
        Self((rank << 3 | file) & 63)
    }

    /// Every square, a1 to h8
    pub fn all() -> impl DoubleEndedIterator<Item = Self> + ExactSizeIterator {
        (0..64).map(Self)
    }

    /// The square's number, 0 (a1) to 63 (h8)
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The square's number, 0 (a1) to 63 (h8)
    #[must_use]
    pub const fn number(self) -> u8 {
        self.0
    }

    /// The square's file, 0 (a) to 7 (h)
    #[must_use]
    pub const fn file(self) -> u8 {
        self.0 & 7
    }

    /// The square's rank, 0 (1) to 7 (8)
    #[must_use]
    pub const fn rank(self) -> u8 {
        self.0 >> 3
    }

    /// The square `files` to the right and `ranks` up, if it is on the board
    #[must_use]
    pub const fn offset(self, files: i8, ranks: i8) -> Option<Self> {
        let file = self.file().cast_signed() + files;
        let rank = self.rank().cast_signed() + ranks;
        if file >= 0 && file < 8 && rank >= 0 && rank < 8 {
            Some(Self::at(file.cast_unsigned(), rank.cast_unsigned()))
        } else {
            None
        }
    }

    /// The square opposite, as the board turned half way round puts it
    #[must_use]
    pub const fn flip(self) -> Self {
        Self(63 - self.0)
    }

    /// Whether the square is dark, as a1 is
    #[must_use]
    pub const fn is_dark(self) -> bool {
        (self.file() + self.rank()).is_multiple_of(2)
    }

    /// The square a name such as "e4" names
    #[must_use]
    pub const fn parse(name: &str) -> Option<Self> {
        match name.as_bytes() {
            &[file @ b'a'..=b'h', rank @ b'1'..=b'8'] => Some(Self::at(file - b'a', rank - b'1')),
            _ => None,
        }
    }
}

impl fmt::Display for Square {
    /// The square's name, e.g. "e4"
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}{}", char::from(b'a' + self.file()), char::from(b'1' + self.rank()))
    }
}

/// A side
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Color {
    /// White
    White,
    /// Black
    Black,
}

impl Color {
    /// The other side
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::White => Self::Black,
            Self::Black => Self::White,
        }
    }

    /// "white" or "black"
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::White => "white",
            Self::Black => "black",
        }
    }

    /// Which way the side's pawns go: 1 rank up for White, 1 down for Black
    #[must_use]
    pub const fn forward(self) -> i8 {
        match self {
            Self::White => 1,
            Self::Black => -1,
        }
    }

    /// The side's back rank: 0 (1) for White, 7 (8) for Black
    #[must_use]
    pub const fn back_rank(self) -> u8 {
        match self {
            Self::White => 0,
            Self::Black => 7,
        }
    }
}

/// What a piece is
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    /// A pawn
    Pawn,
    /// A knight
    Knight,
    /// A bishop
    Bishop,
    /// A rook
    Rook,
    /// A queen
    Queen,
    /// A king
    King,
}

/// The roles, pawn to king
pub const ROLES: [Role; 6] = [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King];

impl Role {
    /// The role's name in lower case, e.g. "knight"
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Pawn => "pawn",
            Self::Knight => "knight",
            Self::Bishop => "bishop",
            Self::Rook => "rook",
            Self::Queen => "queen",
            Self::King => "king",
        }
    }

    /// The role a lower-case name names
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        ROLES.into_iter().find(|role| role.name() == name)
    }

    /// The role's letter in upper case, as SAN and FEN write it: P, N, B, R, Q or K
    #[must_use]
    pub const fn letter(self) -> char {
        match self {
            Self::Pawn => 'P',
            Self::Knight => 'N',
            Self::Bishop => 'B',
            Self::Rook => 'R',
            Self::Queen => 'Q',
            Self::King => 'K',
        }
    }

    /// The role a letter names, either case
    #[must_use]
    pub const fn from_letter(letter: char) -> Option<Self> {
        match letter.to_ascii_uppercase() {
            'P' => Some(Self::Pawn),
            'N' => Some(Self::Knight),
            'B' => Some(Self::Bishop),
            'R' => Some(Self::Rook),
            'Q' => Some(Self::Queen),
            'K' => Some(Self::King),
            _ => None,
        }
    }
}

/// A piece: its role and side
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Piece {
    /// What it is
    pub role: Role,
    /// Whose it is
    pub color: Color,
}

impl Piece {
    /// A piece
    #[must_use]
    pub const fn new(role: Role, color: Color) -> Self {
        Self { role, color }
    }

    /// The piece's FEN letter: upper case for White, e.g. N, lower case for Black, e.g. n
    #[must_use]
    pub const fn letter(self) -> char {
        match self.color {
            Color::White => self.role.letter(),
            Color::Black => self.role.letter().to_ascii_lowercase(),
        }
    }

    /// The piece a FEN letter names
    #[must_use]
    pub const fn from_letter(letter: char) -> Option<Self> {
        let color = if letter.is_ascii_uppercase() { Color::White } else { Color::Black };
        match Role::from_letter(letter) {
            Some(role) => Some(Self { role, color }),
            None => None,
        }
    }
}

/// The pieces on each square
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Board {
    squares: [Option<Piece>; 64],
}

impl Default for Board {
    fn default() -> Self {
        Self::empty()
    }
}

impl Board {
    /// A board with no pieces
    #[must_use]
    pub const fn empty() -> Self {
        Self { squares: [None; 64] }
    }

    /// The piece on a square
    #[must_use]
    pub const fn get(&self, square: Square) -> Option<Piece> {
        self.squares[square.index()]
    }

    /// Puts a piece on a square, or empties it
    pub const fn set(&mut self, square: Square, piece: Option<Piece>) {
        self.squares[square.index()] = piece;
    }

    /// Takes the piece off a square
    pub const fn take(&mut self, square: Square) -> Option<Piece> {
        self.squares[square.index()].take()
    }

    /// Each square with its piece, if any, a1 to h8
    pub fn squares(&self) -> impl Iterator<Item = (Square, Option<Piece>)> + '_ {
        Square::all().zip(self.squares)
    }

    /// Each piece with its square, a1 to h8
    pub fn pieces(&self) -> impl Iterator<Item = (Square, Piece)> + '_ {
        self.squares().filter_map(|(square, piece)| Some((square, piece?)))
    }

    /// The square of a piece, the first from a1 if there are several
    #[must_use]
    pub fn find(&self, piece: Piece) -> Option<Square> {
        self.pieces().find(|&(_, p)| p == piece).map(|(square, _)| square)
    }

    /// How many of a piece there are
    #[must_use]
    pub fn count(&self, piece: Piece) -> usize {
        self.pieces().filter(|&(_, p)| p == piece).count()
    }

    /// The board part of a FEN, rank 8 first
    #[must_use]
    pub fn fen(&self) -> String {
        let ranks: Vec<String> = (0..8)
            .rev()
            .map(|rank| {
                let mut text = String::new();
                let mut empty = 0;
                for file in 0..8 {
                    match self.get(Square::at(file, rank)) {
                        None => empty += 1,
                        Some(piece) => {
                            if empty > 0 {
                                text += &empty.to_string();
                                empty = 0;
                            }
                            text.push(piece.letter());
                        }
                    }
                }
                if empty > 0 {
                    text += &empty.to_string();
                }
                text
            })
            .collect();
        ranks.join("/")
    }

    /// The board a FEN's board part sets out, rank 8 first
    #[must_use]
    pub fn from_fen(text: &str) -> Option<Self> {
        let mut board = Self::empty();
        let ranks: Vec<&str> = text.split('/').collect();
        if ranks.len() != 8 {
            return None;
        }
        for (rank, row) in (0..8).rev().zip(ranks) {
            let mut file = 0u8;
            for c in row.chars() {
                if let Some(skip) = c.to_digit(10).filter(|n| (1..=8).contains(n)) {
                    file += u8::try_from(skip).ok()?;
                } else {
                    let piece = Piece::from_letter(c)?;
                    if file > 7 {
                        return None;
                    }
                    board.set(Square::at(file, rank), Some(piece));
                    file += 1;
                }
            }
            if file != 8 {
                return None;
            }
        }
        Some(board)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_squares() {
        let e4 = Square::parse("e4").unwrap();
        assert_eq!((e4.file(), e4.rank(), e4.to_string()), (4, 3, "e4".to_string()));
        assert_eq!(e4.offset(3, 4), Square::parse("h8"));
        assert_eq!(e4.offset(4, 0), None);
        assert_eq!(Square::parse("i1"), None);
    }

    #[test]
    fn reads_and_writes_board_fen() {
        let fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR";
        assert_eq!(Board::from_fen(fen).unwrap().fen(), fen);
        assert_eq!(Board::from_fen("8/8/8/8/8/8/8/9"), None);
    }
}
