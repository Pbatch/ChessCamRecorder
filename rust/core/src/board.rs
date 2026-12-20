//! The pieces on the board. Squares are numbered 0 (a1) to 63 (h8): a1, b1, ..., h1, a2, ..., h8.

pub type Square = u8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Color {
    White,
    Black,
}

impl Color {
    pub fn opposite(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }

    /// The first piece code of the colour: 1 for White, 7 for Black
    pub fn base(self) -> i8 {
        match self {
            Color::White => 1,
            Color::Black => 7,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Color::White => "white",
            Color::Black => "black",
        }
    }
}

/// Roles in code order: a piece's code is its role's index plus its colour's base
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

pub const ROLES: [Role; 6] = [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King];

impl Role {
    pub fn index(self) -> i8 {
        self as i8
    }

    pub fn from_index(index: i8) -> Role {
        ROLES[index as usize]
    }

    pub fn name(self) -> &'static str {
        match self {
            Role::Pawn => "pawn",
            Role::Knight => "knight",
            Role::Bishop => "bishop",
            Role::Rook => "rook",
            Role::Queen => "queen",
            Role::King => "king",
        }
    }

    pub fn from_name(name: &str) -> Option<Role> {
        ROLES.into_iter().find(|role| role.name() == name)
    }

    /// The letter SAN gives the role, "" for a pawn
    pub fn letter(self) -> &'static str {
        match self {
            Role::Pawn => "",
            Role::Knight => "N",
            Role::Bishop => "B",
            Role::Rook => "R",
            Role::Queen => "Q",
            Role::King => "K",
        }
    }

    /// The role a SAN or UCI letter names, of N, B, R, Q, K, either case
    pub fn from_letter(letter: char) -> Option<Role> {
        match letter.to_ascii_uppercase() {
            'N' => Some(Role::Knight),
            'B' => Some(Role::Bishop),
            'R' => Some(Role::Rook),
            'Q' => Some(Role::Queen),
            'K' => Some(Role::King),
            _ => None,
        }
    }
}

pub const FILE_NAMES: &[u8; 8] = b"abcdefgh";

#[inline]
pub fn square_file(square: Square) -> u8 {
    square & 7
}

#[inline]
pub fn square_rank(square: Square) -> u8 {
    square >> 3
}

pub fn make_square(square: Square) -> String {
    let mut name = String::with_capacity(2);
    name.push(FILE_NAMES[square_file(square) as usize] as char);
    name.push((b'1' + square_rank(square)) as char);
    name
}

pub fn parse_square(name: &str) -> Option<Square> {
    let bytes = name.as_bytes();
    if bytes.len() != 2 || !(b'a'..=b'h').contains(&bytes[0]) || !(b'1'..=b'8').contains(&bytes[1]) {
        return None;
    }
    Some((bytes[0] - b'a') + 8 * (bytes[1] - b'1'))
}

/// A piece as a number: 0 for an empty square, 1-6 white pawn to king, 7-12 black pawn to king
#[inline]
pub fn code(role: Role, color: Color) -> i8 {
    role.index() + color.base()
}

/// The role of a non-zero piece code
#[inline]
pub fn role_of(code: i8) -> Role {
    Role::from_index((code - 1) % 6)
}

/// The colour of a non-zero piece code
#[inline]
pub fn color_of(code: i8) -> Color {
    if code <= 6 { Color::White } else { Color::Black }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Board {
    pub squares: [i8; 64],
}

impl Default for Board {
    fn default() -> Self {
        Board::empty()
    }
}

impl Board {
    pub fn empty() -> Board {
        Board { squares: [0; 64] }
    }

    pub fn get(&self, square: Square) -> Option<(Role, Color)> {
        let piece = self.squares[square as usize];
        (piece != 0).then(|| (role_of(piece), color_of(piece)))
    }

    pub fn has(&self, square: Square) -> bool {
        self.squares[square as usize] != 0
    }

    pub fn set(&mut self, square: Square, role: Role, color: Color) {
        self.squares[square as usize] = code(role, color);
    }
}

const FEN_LETTERS: &[u8; 12] = b"PNBRQKpnbrqk";

/// The board part of a FEN, rank 8 first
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
            text.push(FEN_LETTERS[(piece - 1) as usize] as char);
        }
        if empty > 0 {
            text.push_str(&empty.to_string());
        }
        ranks.push(text);
    }
    ranks.join("/")
}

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
                board.squares[8 * (7 - i) + file] = letter as i8 + 1;
                file += 1;
            }
        }
        if file != 8 {
            return None;
        }
    }
    Some(board)
}
