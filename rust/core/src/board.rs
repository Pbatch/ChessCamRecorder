//! The pieces on the board. Squares are numbered 0 (a1) to 63 (h8): a1, b1, ..., h1, a2, ..., h8.

/// A square, 0 (a1) to 63 (h8)
pub type Square = u8;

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

    /// The first piece code of the colour: 1 for White, 7 for Black
    #[must_use]
    pub const fn base(self) -> i8 {
        match self {
            Self::White => 1,
            Self::Black => 7,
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
}

/// Roles in code order: a piece's code is its role's index plus its colour's base
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    /// A pawn
    Pawn = 0,
    /// A knight
    Knight = 1,
    /// A bishop
    Bishop = 2,
    /// A rook
    Rook = 3,
    /// A queen
    Queen = 4,
    /// A king
    King = 5,
}

/// The roles in code order
pub const ROLES: [Role; 6] = [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King];

impl Role {
    /// The role's place in ROLES
    #[must_use]
    pub const fn index(self) -> i8 {
        self as i8
    }

    /// The role at a place in ROLES, 0 to 5
    #[must_use]
    #[expect(clippy::cast_sign_loss, reason = "an index is 0 to 5")]
    pub const fn from_index(index: i8) -> Self {
        ROLES[index as usize]
    }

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

    /// The letter SAN gives the role, "" for a pawn
    #[must_use]
    pub const fn letter(self) -> &'static str {
        match self {
            Self::Pawn => "",
            Self::Knight => "N",
            Self::Bishop => "B",
            Self::Rook => "R",
            Self::Queen => "Q",
            Self::King => "K",
        }
    }

    /// The role a SAN or UCI letter names, of N, B, R, Q, K, either case
    #[must_use]
    pub const fn from_letter(letter: char) -> Option<Self> {
        match letter.to_ascii_uppercase() {
            'N' => Some(Self::Knight),
            'B' => Some(Self::Bishop),
            'R' => Some(Self::Rook),
            'Q' => Some(Self::Queen),
            'K' => Some(Self::King),
            _ => None,
        }
    }
}

/// The files' letters, a to h
pub const FILE_NAMES: &[u8; 8] = b"abcdefgh";

/// The square's file, 0 (a) to 7 (h)
#[inline]
#[must_use]
pub const fn square_file(square: Square) -> u8 {
    square & 7
}

/// The square's rank, 0 (1) to 7 (8)
#[inline]
#[must_use]
pub const fn square_rank(square: Square) -> u8 {
    square >> 3
}

/// The square's name, e.g. "e4"
#[must_use]
pub fn make_square(square: Square) -> String {
    let mut name = String::with_capacity(2);
    name.push(FILE_NAMES[square_file(square) as usize] as char);
    name.push((b'1' + square_rank(square)) as char);
    name
}

/// The square a name such as "e4" names
#[must_use]
pub fn parse_square(name: &str) -> Option<Square> {
    let bytes = name.as_bytes();
    if bytes.len() != 2 || !(b'a'..=b'h').contains(&bytes[0]) || !(b'1'..=b'8').contains(&bytes[1]) {
        return None;
    }
    Some((bytes[0] - b'a') + 8 * (bytes[1] - b'1'))
}

/// A piece as a number: 0 for an empty square, 1-6 white pawn to king, 7-12 black pawn to king
#[inline]
#[must_use]
pub const fn code(role: Role, color: Color) -> i8 {
    role.index() + color.base()
}

/// The role of a non-zero piece code
#[inline]
#[must_use]
pub const fn role_of(code: i8) -> Role {
    Role::from_index((code - 1) % 6)
}

/// The colour of a non-zero piece code
#[inline]
#[must_use]
pub const fn color_of(code: i8) -> Color {
    if code <= 6 { Color::White } else { Color::Black }
}

/// The pieces on each square
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Board {
    /// Each square's piece code, by square
    pub squares: [i8; 64],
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
        Self { squares: [0; 64] }
    }

    /// The piece on a square
    #[must_use]
    pub fn get(&self, square: Square) -> Option<(Role, Color)> {
        let piece = self.squares[square as usize];
        (piece != 0).then(|| (role_of(piece), color_of(piece)))
    }

    /// Whether a square has a piece
    #[must_use]
    pub const fn has(&self, square: Square) -> bool {
        self.squares[square as usize] != 0
    }

    /// Puts a piece on a square
    pub const fn set(&mut self, square: Square, role: Role, color: Color) {
        self.squares[square as usize] = code(role, color);
    }
}

const FEN_LETTERS: &[u8; 12] = b"PNBRQKpnbrqk";

/// The board part of a FEN, rank 8 first
#[must_use]
pub fn make_board_fen(board: &Board) -> String {
    let mut ranks: Vec<String> = Vec::with_capacity(8);
    for rank in (0..8).rev() {
        let mut text = String::new();
        let mut empty = 0;
        for file in 0..8 {
            let piece = board.squares[8 * rank + file];
            if piece == 0 {
                empty += 1;
                continue;
            }
            if empty > 0 {
                text.push_str(&empty.to_string());
                empty = 0;
            }
            #[expect(clippy::cast_sign_loss, reason = "a piece code is 1 to 12")]
            let letter = FEN_LETTERS[(piece - 1) as usize];
            text.push(letter as char);
        }
        if empty > 0 {
            text.push_str(&empty.to_string());
        }
        ranks.push(text);
    }
    ranks.join("/")
}

/// The board a FEN's board part sets out, rank 8 first
#[must_use]
pub fn parse_board_fen(text: &str) -> Option<Board> {
    let mut board = Board::empty();
    let ranks: Vec<&str> = text.split('/').collect();
    if ranks.len() != 8 {
        return None;
    }
    for (i, rank) in ranks.iter().enumerate() {
        let mut file = 0usize;
        for c in rank.chars() {
            if ('1'..='8').contains(&c) {
                file += (c as u8 - b'0') as usize;
            } else {
                let letter = FEN_LETTERS.iter().position(|&l| l as char == c)?;
                if file > 7 {
                    return None;
                }
                #[expect(clippy::cast_possible_truncation, reason = "there are 12 letters")]
                let letter = letter as i8;
                board.squares[8 * (7 - i) + file] = letter + 1;
                file += 1;
            }
        }
        if file != 8 {
            return None;
        }
    }
    Some(board)
}
