//! A standard chess position, with legal moves listed in the same order as the TypeScript listed them.

use std::fmt;
use std::sync::OnceLock;

use crate::board::{
    Board, Color, Role, Square, code, color_of, make_board_fen, make_square, parse_board_fen, parse_square, role_of,
    square_file, square_rank,
};
use crate::js;

/// A move from one square to another, with the piece a pawn promotes to. Castling is the king's move, e.g. e1 to g1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Move {
    /// The square the piece leaves
    pub from: Square,
    /// The square the piece goes to
    pub to: Square,
    /// The piece a pawn promotes to
    pub promotion: Option<Role>,
}

impl Move {
    /// A move with no promotion
    #[must_use]
    pub const fn new(from: Square, to: Square) -> Self {
        Self { from, to, promotion: None }
    }

    /// The move as one number: from, to (6 bits each) and the promotion's role index + 1 (0 for none)
    #[must_use]
    pub fn encode(self) -> u32 {
        u32::from(self.from) | (u32::from(self.to) << 6) | (self.promotion.map_or(0, |r| r as u32 + 1) << 12)
    }

    /// The move `encode` gave the number of
    #[must_use]
    pub fn decode(value: u32) -> Self {
        let promotion = (value >> 12) & 7;
        Self {
            from: (value & 63) as u8,
            to: ((value >> 6) & 63) as u8,
            promotion: (promotion != 0).then(|| Role::from_index(promotion as i8 - 1)),
        }
    }
}

/// Everything a FEN says, before it is checked to be a legal position
#[derive(Clone, Debug, PartialEq)]
pub struct Setup {
    /// The pieces
    pub board: Board,
    /// The side to move
    pub turn: Color,
    /// Bits: 1 white king's side, 2 white queen's side, 4 black king's side, 8 black queen's side
    pub castling: u8,
    /// The square a pawn passed over on the last move
    pub ep_square: Option<Square>,
    /// Moves since the last capture or pawn move, for the fifty-move rule
    pub halfmoves: f64,
    /// The number of the move, from 1, going up after Black's
    pub fullmoves: f64,
}

impl Setup {
    /// An empty board, White to move
    #[must_use]
    pub const fn empty() -> Self {
        Self { board: Board::empty(), turn: Color::White, castling: 0, ep_square: None, halfmoves: 0.0, fullmoves: 1.0 }
    }
}

/// Why a setup is not a legal position
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IllegalSetup {
    /// No pieces at all
    Empty,
    /// A side without exactly one king
    Kings,
    /// The side not to move is in check
    OppositeCheck,
    /// A pawn on the first or last rank
    PawnsOnBackrank,
}

impl IllegalSetup {
    /// The reason's name, e.g. "opposite-check"
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Kings => "kings",
            Self::OppositeCheck => "opposite-check",
            Self::PawnsOnBackrank => "pawns-on-backrank",
        }
    }
}

/// A FEN that can't be read
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FenError(pub String);

impl fmt::Display for FenError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Invalid FEN: {}", self.0)
    }
}

/// Why a FEN gives no position
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PositionError {
    /// The FEN can't be read
    Fen(FenError),
    /// The FEN's position isn't legal
    Illegal(IllegalSetup),
}

impl fmt::Display for PositionError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Fen(error) => error.fmt(f),
            Self::Illegal(reason) => write!(f, "Illegal position: {}", reason.name()),
        }
    }
}

/// The game's result: Some(winner), or None for a draw
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    /// The side that won, or None for a draw
    pub winner: Option<Color>,
}

const WHITE_KING_SIDE: u8 = 1;
const WHITE_QUEEN_SIDE: u8 = 2;
const BLACK_KING_SIDE: u8 = 4;
const BLACK_QUEEN_SIDE: u8 = 8;

/// The rights lost when a piece moves from or to a corner
const fn corner_rights(square: Square) -> u8 {
    match square {
        0 => WHITE_QUEEN_SIDE,
        7 => WHITE_KING_SIDE,
        56 => BLACK_QUEEN_SIDE,
        63 => BLACK_KING_SIDE,
        _ => 0,
    }
}

const PAWN: i8 = 0;
const KNIGHT: i8 = 1;
const BISHOP: i8 = 2;
const ROOK: i8 = 3;
const QUEEN: i8 = 4;
const KING: i8 = 5;
/// Promotions in the order moves are listed
const PROMOTIONS: [Role; 4] = [Role::Queen, Role::Rook, Role::Bishop, Role::Knight];

struct Tables {
    knight: Vec<Vec<Square>>,
    king: Vec<Vec<Square>>,
    rook: Vec<Vec<Vec<Square>>>,
    bishop: Vec<Vec<Vec<Square>>>,
}

/// The squares a step or a slide reaches from each square, by direction
fn targets(steps: &[(i8, i8)], slide: bool) -> Vec<Vec<Vec<Square>>> {
    (0..64u8)
        .map(|from| {
            steps
                .iter()
                .map(|&(df, dr)| {
                    let mut squares = Vec::new();
                    let mut file = square_file(from).cast_signed() + df;
                    let mut rank = square_rank(from).cast_signed() + dr;
                    while (0..8).contains(&file) && (0..8).contains(&rank) {
                        squares.push((8 * rank + file).cast_unsigned());
                        if !slide {
                            break;
                        }
                        file += df;
                        rank += dr;
                    }
                    squares
                })
                .collect()
        })
        .collect()
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let flat = |rays: Vec<Vec<Vec<Square>>>| rays.into_iter().map(|r| r.concat()).collect();
        Tables {
            knight: flat(targets(&[(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)], false)),
            king: flat(targets(&[(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)], false)),
            rook: targets(&[(0, 1), (1, 0), (0, -1), (-1, 0)], true),
            bishop: targets(&[(1, 1), (1, -1), (-1, -1), (-1, 1)], true),
        }
    })
}

/// Whether a piece of `by` attacks the square
#[expect(clippy::cast_sign_loss, reason = "the square is checked to be on the board")]
fn is_attacked(squares: &[i8; 64], square: Square, by: Color) -> bool {
    let t = tables();
    let b = by.base();
    let file = square_file(square);
    // Pawns attack forwards, so a white attacker is below the square and a black one above
    let behind: i16 = if by == Color::White { -8 } else { 8 };
    let pawn_at = |offset: i16| {
        let from = i16::from(square) + behind + offset;
        (0..64).contains(&from) && squares[from as usize] == b + PAWN
    };
    if file > 0 && pawn_at(-1) {
        return true;
    }
    if file < 7 && pawn_at(1) {
        return true;
    }
    if t.knight[square as usize].iter().any(|&from| squares[from as usize] == b + KNIGHT) {
        return true;
    }
    if t.king[square as usize].iter().any(|&from| squares[from as usize] == b + KING) {
        return true;
    }
    for ray in &t.rook[square as usize] {
        for &from in ray {
            let piece = squares[from as usize];
            if piece == 0 {
                continue;
            }
            if piece == b + ROOK || piece == b + QUEEN {
                return true;
            }
            break;
        }
    }
    for ray in &t.bishop[square as usize] {
        for &from in ray {
            let piece = squares[from as usize];
            if piece == 0 {
                continue;
            }
            if piece == b + BISHOP || piece == b + QUEEN {
                return true;
            }
            break;
        }
    }
    false
}

/// The square of the colour's king, or 64 if it has none (indexOf's -1, which never matches a square)
#[expect(clippy::cast_possible_truncation, reason = "a square is below 64")]
fn find_king(squares: &[i8; 64], color: Color) -> Square {
    squares.iter().position(|&p| p == color.base() + KING).map_or(64, |s| s as Square)
}

fn attacked_or_kingless(squares: &[i8; 64], king: Square, by: Color) -> bool {
    // With no king, the TypeScript looked at square -1, which nothing attacks but a pawn read out of range
    king < 64 && is_attacked(squares, king, by)
}

/// A legal position
#[derive(Clone, Debug, PartialEq)]
pub struct Position {
    /// The pieces
    pub board: Board,
    /// The side to move
    pub turn: Color,
    /// The castling rights left, as `Setup::castling`
    pub castling: u8,
    /// The square a pawn passed over on the last move, whether or not it can be taken there
    pub ep_square: Option<Square>,
    /// Moves since the last capture or pawn move, for the fifty-move rule
    pub halfmoves: f64,
    /// The number of the move, from 1, going up after Black's
    pub fullmoves: f64,
}

impl Position {
    /// The standard start position
    ///
    /// # Panics
    ///
    /// Never: the start position is legal
    #[must_use]
    #[expect(clippy::expect_used, reason = "the start position is legal")]
    pub fn default_position() -> Self {
        Self::from_fen(crate::START_FEN).expect("the start position is legal")
    }

    /// Why the setup is not a legal position, if it isn't
    #[must_use]
    pub fn validate(setup: &Setup) -> Option<IllegalSetup> {
        let squares = &setup.board.squares;
        if squares.iter().all(|&p| p == 0) {
            return Some(IllegalSetup::Empty);
        }
        let kings = |color: Color| squares.iter().filter(|&&p| p == color.base() + KING).count();
        if kings(Color::White) != 1 || kings(Color::Black) != 1 {
            return Some(IllegalSetup::Kings);
        }
        let other = setup.turn.opposite();
        if is_attacked(squares, find_king(squares, other), setup.turn) {
            return Some(IllegalSetup::OppositeCheck);
        }
        for file in 0..8 {
            for square in [file, 56 + file] {
                if squares[square] == 1 + PAWN || squares[square] == 7 + PAWN {
                    return Some(IllegalSetup::PawnsOnBackrank);
                }
            }
        }
        None
    }

    /// The position, with castling rights and an en passant square the board can't have dropped
    ///
    /// # Errors
    ///
    /// If the setup isn't a legal position
    #[expect(clippy::cast_sign_loss, reason = "the square is checked to be on the board")]
    pub fn from_setup(setup: &Setup) -> Result<Self, IllegalSetup> {
        if let Some(reason) = Self::validate(setup) {
            return Err(reason);
        }
        let squares = &setup.board.squares;
        let mut castling = 0;
        for (right, king, rook, color) in [
            (WHITE_KING_SIDE, 4, 7, Color::White),
            (WHITE_QUEEN_SIDE, 4, 0, Color::White),
            (BLACK_KING_SIDE, 60, 63, Color::Black),
            (BLACK_QUEEN_SIDE, 60, 56, Color::Black),
        ] {
            if setup.castling & right != 0
                && squares[king] == color.base() + KING
                && squares[rook] == color.base() + ROOK
            {
                castling |= right;
            }
        }
        let mut ep_square = setup.ep_square;
        if let Some(ep) = ep_square {
            // On the square behind a pawn that has just moved two squares
            let forward: i16 = if setup.turn == Color::White { 8 } else { -8 };
            let at = |offset: i16| {
                let square = i16::from(ep) + offset;
                if (0..64).contains(&square) { Some(squares[square as usize]) } else { None }
            };
            let valid = square_rank(ep) == (if setup.turn == Color::White { 5 } else { 2 })
                && squares[ep as usize] == 0
                && at(-forward) == Some(setup.turn.opposite().base() + PAWN)
                && at(forward) == Some(0);
            if !valid {
                ep_square = None;
            }
        }
        Ok(Self {
            board: setup.board.clone(),
            turn: setup.turn,
            castling,
            ep_square,
            halfmoves: setup.halfmoves,
            fullmoves: setup.fullmoves,
        })
    }

    /// The position a FEN gives
    ///
    /// # Errors
    ///
    /// If the FEN can't be read or isn't a legal position
    pub fn from_fen(fen: &str) -> Result<Self, PositionError> {
        let setup = parse_fen(fen).map_err(PositionError::Fen)?;
        Self::from_setup(&setup).map_err(PositionError::Illegal)
    }

    /// The setup, with the en passant square only if a pawn can legally take there
    #[must_use]
    pub fn to_setup(&self) -> Setup {
        Setup {
            board: self.board.clone(),
            turn: self.turn,
            castling: self.castling,
            ep_square: self.legal_ep_square(),
            halfmoves: self.halfmoves,
            fullmoves: self.fullmoves,
        }
    }

    /// The position as FEN, with the en passant square only if a pawn can legally take there
    #[must_use]
    pub fn fen(&self) -> String {
        make_fen(&self.to_setup())
    }

    /// Whether the side to move is in check
    #[must_use]
    pub fn is_check(&self) -> bool {
        let squares = &self.board.squares;
        attacked_or_kingless(squares, find_king(squares, self.turn), self.turn.opposite())
    }

    /// Every legal move, by the square it is from, then the square it goes to (castling counts as going to the rook's
    /// square), with promotions queen first
    #[must_use]
    #[expect(clippy::too_many_lines, reason = "keeps the TypeScript's move generation line for line")]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "each square is checked to be on the board before it is cast"
    )]
    pub fn legal_moves(&self) -> Vec<Move> {
        let mut squares = self.board.squares;
        let t = tables();
        let us = self.turn;
        let them = us.opposite();
        let ours = us.base();
        let king = find_king(&squares, us);
        let forward: i16 = if us == Color::White { 8 } else { -8 };
        let start_rank = if us == Color::White { 1 } else { 6 };
        let last_rank = if us == Color::White { 7 } else { 0 };
        let mut moves: Vec<Move> = Vec::new();
        // Destinations from one square, with the square they sort by
        let mut dests: Vec<(Square, Square)> = Vec::new();

        let is_ours = |piece: i8| piece >= ours && piece < ours + 6;
        let is_theirs = |piece: i8| piece != 0 && !is_ours(piece);

        for from in 0..64u8 {
            let piece = squares[from as usize];
            if !is_ours(piece) {
                continue;
            }
            dests.clear();
            let role = piece - ours;
            // Whether the move leaves the king safe, tried on the board and undone
            let mut add = |squares: &mut [i8; 64],
                           dests: &mut Vec<(Square, Square)>,
                           to: Square,
                           captured: Square,
                           key: Square| {
                let taken = squares[captured as usize];
                let target = squares[to as usize];
                squares[captured as usize] = 0;
                squares[to as usize] = piece;
                squares[from as usize] = 0;
                let safe = !attacked_or_kingless(squares, if from == king { to } else { king }, them);
                squares[from as usize] = piece;
                squares[to as usize] = target;
                squares[captured as usize] = taken;
                if safe {
                    dests.push((to, key));
                }
            };
            if role == PAWN {
                let one = i16::from(from) + forward;
                if (0..64).contains(&one) && squares[one as usize] == 0 {
                    add(&mut squares, &mut dests, one as Square, one as Square, one as Square);
                    let two = one + forward;
                    if square_rank(from) == start_rank && squares[two as usize] == 0 {
                        add(&mut squares, &mut dests, two as Square, two as Square, two as Square);
                    }
                }
                for side in [-1i16, 1] {
                    let file = i16::from(square_file(from)) + side;
                    if !(0..=7).contains(&file) {
                        continue;
                    }
                    let to = one + side;
                    if !(0..64).contains(&to) {
                        continue;
                    }
                    let to = to as Square;
                    if is_theirs(squares[to as usize]) {
                        add(&mut squares, &mut dests, to, to, to);
                    } else if Some(to) == self.ep_square {
                        add(&mut squares, &mut dests, to, (i16::from(to) - forward) as Square, to);
                    }
                }
            } else if role == KNIGHT || role == KING {
                let steps = if role == KNIGHT { &t.knight[from as usize] } else { &t.king[from as usize] };
                for &to in steps {
                    if !is_ours(squares[to as usize]) {
                        add(&mut squares, &mut dests, to, to, to);
                    }
                }
                if role == KING {
                    self.castling_moves(from, &mut squares, &mut dests, &mut add);
                }
            } else {
                let rays: Vec<&Vec<Square>> = if role == BISHOP {
                    t.bishop[from as usize].iter().collect()
                } else if role == ROOK {
                    t.rook[from as usize].iter().collect()
                } else {
                    t.rook[from as usize].iter().chain(t.bishop[from as usize].iter()).collect()
                };
                for ray in rays {
                    for &to in ray {
                        let target = squares[to as usize];
                        if is_ours(target) {
                            break;
                        }
                        add(&mut squares, &mut dests, to, to, to);
                        if target != 0 {
                            break;
                        }
                    }
                }
            }
            dests.sort_by_key(|&(_, key)| key);
            for &(to, _) in &dests {
                if role == PAWN && square_rank(to) == last_rank {
                    for promotion in PROMOTIONS {
                        moves.push(Move { from, to, promotion: Some(promotion) });
                    }
                } else {
                    moves.push(Move::new(from, to));
                }
            }
        }
        moves
    }

    fn castling_moves<F>(&self, from: Square, squares: &mut [i8; 64], dests: &mut Vec<(Square, Square)>, add: &mut F)
    where
        F: FnMut(&mut [i8; 64], &mut Vec<(Square, Square)>, Square, Square, Square),
    {
        let white = self.turn == Color::White;
        let them = self.turn.opposite();
        let home: Square = if white { 4 } else { 60 };
        if from != home || is_attacked(squares, home, them) {
            return;
        }
        let rook = self.turn.base() + ROOK;
        let h = home as usize;
        // The king's side: f and g empty, and the king not passing through check on f
        if self.castling & (if white { WHITE_KING_SIDE } else { BLACK_KING_SIDE }) != 0
            && squares[h + 3] == rook
            && squares[h + 1] == 0
            && squares[h + 2] == 0
            && !is_attacked(squares, home + 1, them)
        {
            add(squares, dests, home + 2, home + 2, home + 3);
        }
        // The queen's side: b, c and d empty, and the king not passing through check on d
        if self.castling & (if white { WHITE_QUEEN_SIDE } else { BLACK_QUEEN_SIDE }) != 0
            && squares[h - 4] == rook
            && squares[h - 1] == 0
            && squares[h - 2] == 0
            && squares[h - 3] == 0
            && !is_attacked(squares, home - 1, them)
        {
            add(squares, dests, home - 2, home - 2, home - 4);
        }
    }

    /// Whether a move is legal here
    #[must_use]
    pub fn is_legal(&self, mv: Move) -> bool {
        self.legal_moves().contains(&mv)
    }

    /// Plays a move, which must be legal
    pub fn play(&mut self, mv: Move) {
        let squares = &mut self.board.squares;
        let Move { from, to, promotion } = mv;
        let piece = squares[from as usize];
        let role = role_of(piece);
        let color = color_of(piece);
        let ep = self.ep_square;
        self.ep_square = None;
        self.halfmoves += 1.0;
        if squares[to as usize] != 0 {
            self.halfmoves = 0.0;
        }
        if role == Role::Pawn {
            self.halfmoves = 0.0;
            if Some(to) == ep {
                let captured = if color == Color::White { to - 8 } else { to + 8 };
                squares[captured as usize] = 0;
            } else if (i16::from(to) - i16::from(from)).abs() == 16 {
                self.ep_square = Some(u8::midpoint(from, to));
            }
        } else if role == Role::King {
            self.castling &= if color == Color::White {
                !(WHITE_KING_SIDE | WHITE_QUEEN_SIDE)
            } else {
                !(BLACK_KING_SIDE | BLACK_QUEEN_SIDE)
            };
            let (f, t) = (from as usize, to as usize);
            if t == f + 2 {
                squares[f + 1] = squares[f + 3];
                squares[f + 3] = 0;
            } else if f == t + 2 {
                squares[f - 1] = squares[f - 4];
                squares[f - 4] = 0;
            }
        }
        self.castling &= !(corner_rights(from) | corner_rights(to));
        squares[to as usize] = promotion.map_or(piece, |promotion| code(promotion, color));
        squares[from as usize] = 0;
        if color == Color::Black {
            self.fullmoves += 1.0;
        }
        self.turn = color.opposite();
    }

    /// Whether the side to move is checkmated
    #[must_use]
    pub fn is_checkmate(&self) -> bool {
        self.is_check() && self.legal_moves().is_empty()
    }

    /// Whether the side to move is stalemated
    #[must_use]
    pub fn is_stalemate(&self) -> bool {
        !self.is_check() && self.legal_moves().is_empty()
    }

    /// Neither side has the pieces to mate, even with the other's help
    #[must_use]
    pub fn is_insufficient_material(&self) -> bool {
        self.insufficient(Color::White) && self.insufficient(Color::Black)
    }

    fn insufficient(&self, color: Color) -> bool {
        let squares = &self.board.squares;
        let b = color.base();
        let own = |role: i8| squares.iter().filter(|&&p| p == b + role).count();
        if own(PAWN) + own(ROOK) + own(QUEEN) > 0 {
            return false;
        }
        let others = color.opposite().base();
        if own(KNIGHT) > 0 {
            // A lone knight, against a king and only queens, can't mate
            return own(KNIGHT) + own(BISHOP) == 1
                && squares
                    .iter()
                    .all(|&p| p == 0 || p < others || p >= others + 6 || p == others + KING || p == others + QUEEN);
        }
        if own(BISHOP) > 0 {
            // Bishops all on one colour, with no pawns or knights on the board at all
            let mut light = false;
            let mut dark = false;
            for (square, &piece) in squares.iter().enumerate() {
                if piece == 1 + BISHOP || piece == 7 + BISHOP {
                    #[expect(clippy::cast_possible_truncation, reason = "a square is below 64")]
                    let square = square as u8;
                    if (square_file(square) + square_rank(square)).is_multiple_of(2) {
                        dark = true;
                    } else {
                        light = true;
                    }
                }
            }
            return !(light && dark)
                && squares.iter().all(|p| ![1 + PAWN, 7 + PAWN, 1 + KNIGHT, 7 + KNIGHT].contains(p));
        }
        true
    }

    /// The game's result, if it is over by checkmate, stalemate or insufficient material
    #[must_use]
    pub fn outcome(&self) -> Option<Outcome> {
        if self.is_checkmate() {
            return Some(Outcome { winner: Some(self.turn.opposite()) });
        }
        if self.is_insufficient_material() || self.is_stalemate() {
            return Some(Outcome { winner: None });
        }
        None
    }

    /// The en passant square, if a pawn can legally take there
    #[must_use]
    pub fn legal_ep_square(&self) -> Option<Square> {
        let ep = self.ep_square?;
        let pawn = self.turn.base() + PAWN;
        self.legal_moves().iter().any(|mv| mv.to == ep && self.board.squares[mv.from as usize] == pawn).then_some(ep)
    }

    /// The position without the move counters, which differ between move orders that reach it
    #[must_use]
    pub fn key(&self) -> String {
        let fen = self.fen();
        fen.split(' ').take(4).collect::<Vec<_>>().join(" ")
    }
}

const CASTLING_LETTERS: [(u8, char); 4] =
    [(WHITE_KING_SIDE, 'K'), (WHITE_QUEEN_SIDE, 'Q'), (BLACK_KING_SIDE, 'k'), (BLACK_QUEEN_SIDE, 'q')];

/// Whether castling text matches /^(-|K?Q?k?q?)$/ and isn't empty
fn valid_castling(text: &str) -> bool {
    if text == "-" {
        return true;
    }
    if text.is_empty() {
        return false;
    }
    let mut rest = text;
    for letter in ["K", "Q", "k", "q"] {
        if let Some(tail) = rest.strip_prefix(letter) {
            rest = tail;
        }
    }
    rest.is_empty()
}

/// Reads a FEN. Missing fields after the board take their usual values.
///
/// # Errors
///
/// If the FEN can't be read
pub fn parse_fen(fen: &str) -> Result<Setup, FenError> {
    let error = || FenError(fen.to_string());
    let fields: Vec<&str> = fen.split_whitespace().collect();
    let board = parse_board_fen(fields.first().copied().unwrap_or(""));
    let turn = fields.get(1).copied().unwrap_or("w");
    let castling = fields.get(2).copied().unwrap_or("-");
    let ep = fields.get(3).copied().unwrap_or("-");
    let halfmoves = fields.get(4).map_or(0.0, |text| js::number(text));
    let fullmoves = fields.get(5).map_or(1.0, |text| js::number(text));
    let ep_square = if ep == "-" { None } else { parse_square(ep) };
    #[expect(clippy::float_cmp, reason = "a whole number is exactly its truncation")]
    let whole = |x: f64| x.is_finite() && x == x.trunc();
    let Some(board) = board else { return Err(error()) };
    if (turn != "w" && turn != "b")
        || !valid_castling(castling)
        || (ep != "-" && ep_square.is_none())
        || !whole(halfmoves)
        || halfmoves < 0.0
        || !whole(fullmoves)
        || fullmoves < 1.0
        || fields.len() > 6
    {
        return Err(error());
    }
    let castling = CASTLING_LETTERS.iter().fold(
        0,
        |rights, &(right, letter)| {
            if castling.contains(letter) { rights | right } else { rights }
        },
    );
    Ok(Setup {
        board,
        turn: if turn == "w" { Color::White } else { Color::Black },
        castling,
        ep_square,
        // -0 reads as 0
        halfmoves: halfmoves + 0.0,
        fullmoves,
    })
}

/// A setup as FEN
#[must_use]
pub fn make_fen(setup: &Setup) -> String {
    let castling: String =
        CASTLING_LETTERS.iter().filter(|&&(right, _)| setup.castling & right != 0).map(|&(_, letter)| letter).collect();
    [
        make_board_fen(&setup.board),
        (if setup.turn == Color::White { "w" } else { "b" }).to_string(),
        if castling.is_empty() { "-".to_string() } else { castling },
        setup.ep_square.map_or_else(|| "-".to_string(), make_square),
        js::int_string(setup.halfmoves),
        js::int_string(setup.fullmoves),
    ]
    .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn perft(pos: &Position, depth: u32) -> u64 {
        let moves = pos.legal_moves();
        if depth == 1 {
            return moves.len() as u64;
        }
        moves
            .iter()
            .map(|&mv| {
                let mut next = pos.clone();
                next.play(mv);
                perft(&next, depth - 1)
            })
            .sum()
    }

    #[test]
    fn counts_published_perft() {
        let cases: [(&str, &[u64]); 6] = [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &[20, 400, 8902, 197_281]),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &[48, 2039, 97862]),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43238]),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", &[6, 264, 9467]),
            ("r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", &[6, 264, 9467]),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", &[44, 1486, 62379]),
        ];
        for (fen, counts) in cases {
            let pos = Position::from_fen(fen).unwrap();
            for (depth, &count) in (1..).zip(counts) {
                assert_eq!(perft(&pos, depth), count, "{fen} depth {depth}");
            }
        }
    }

    #[test]
    fn encodes_moves() {
        for mv in [Move::new(12, 28), Move { from: 52, to: 60, promotion: Some(Role::Knight) }] {
            assert_eq!(Move::decode(mv.encode()), mv);
        }
    }
}
