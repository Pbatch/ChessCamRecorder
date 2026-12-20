//! A standard chess position and its legal moves.

use std::fmt;
use std::sync::OnceLock;

use crate::board::{Board, Color, Piece, ROLES, Role, Square};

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

    /// The move as one number: from, to (6 bits each) and the promotion's role (1 pawn to 6 king, 0 for none)
    #[must_use]
    pub fn encode(self) -> u32 {
        let promotion = self.promotion.map_or(0, |role| role as u32 + 1);
        u32::from(self.from.number()) | u32::from(self.to.number()) << 6 | promotion << 12
    }

    /// The move `encode` gave the number of
    #[must_use]
    pub fn decode(value: u32) -> Self {
        let square = |bits: u32| Square::at((bits & 7) as u8, (bits >> 3 & 7) as u8);
        let promotion = ((value >> 12) & 7) as usize;
        Self {
            from: square(value),
            to: square(value >> 6),
            promotion: promotion.checked_sub(1).and_then(|i| ROLES.get(i).copied()),
        }
    }
}

/// Everything a FEN says, before it is checked to be a legal position
#[derive(Clone, Debug, PartialEq, Eq)]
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
    pub halfmoves: u32,
    /// The number of the move, from 1, going up after Black's
    pub fullmoves: u32,
}

impl Setup {
    /// An empty board, White to move
    #[must_use]
    pub const fn empty() -> Self {
        Self { board: Board::empty(), turn: Color::White, castling: 0, ep_square: None, halfmoves: 0, fullmoves: 1 }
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

/// What makes positions the same for repetition: all but the move counters, with the en passant square only if a pawn
/// can take there
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PositionKey {
    board: Board,
    turn: Color,
    castling: u8,
    ep_square: Option<Square>,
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

/// The castling rights of a side, king's side then queen's side
const fn rights(color: Color) -> (u8, u8) {
    match color {
        Color::White => (WHITE_KING_SIDE, WHITE_QUEEN_SIDE),
        Color::Black => (BLACK_KING_SIDE, BLACK_QUEEN_SIDE),
    }
}

/// The rights lost when a piece moves from or to a corner
const fn corner_rights(square: Square) -> u8 {
    match square.number() {
        0 => WHITE_QUEEN_SIDE,
        7 => WHITE_KING_SIDE,
        56 => BLACK_QUEEN_SIDE,
        63 => BLACK_KING_SIDE,
        _ => 0,
    }
}

/// Promotions in the order moves are listed
const PROMOTIONS: [Role; 4] = [Role::Queen, Role::Rook, Role::Bishop, Role::Knight];

const KNIGHT_STEPS: [(i8, i8); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
const KING_STEPS: [(i8, i8); 8] = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)];
const ROOK_STEPS: [(i8, i8); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];
const BISHOP_STEPS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, -1), (-1, 1)];

/// The squares each piece reaches from each square, by square number
struct Tables {
    knight: Vec<Vec<Square>>,
    king: Vec<Vec<Square>>,
    /// Each direction's squares, nearest first
    rook: Vec<Vec<Vec<Square>>>,
    bishop: Vec<Vec<Vec<Square>>>,
}

/// The squares each step (or each slide, with `slide`) reaches from a square, by direction
fn rays(from: Square, steps: &[(i8, i8)], slide: bool) -> Vec<Vec<Square>> {
    steps
        .iter()
        .map(|&(files, ranks)| {
            let mut squares = Vec::new();
            let mut at = from;
            while let Some(next) = at.offset(files, ranks) {
                squares.push(next);
                if !slide {
                    break;
                }
                at = next;
            }
            squares
        })
        .collect()
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let each = |steps: &[(i8, i8)], slide| Square::all().map(|from| rays(from, steps, slide)).collect::<Vec<_>>();
        let flat = |rays: Vec<Vec<Vec<Square>>>| rays.into_iter().map(|r| r.concat()).collect();
        Tables {
            knight: flat(each(&KNIGHT_STEPS, false)),
            king: flat(each(&KING_STEPS, false)),
            rook: each(&ROOK_STEPS, true),
            bishop: each(&BISHOP_STEPS, true),
        }
    })
}

/// Whether a piece of `by` attacks the square
fn is_attacked(board: &Board, square: Square, by: Color) -> bool {
    let t = tables();
    let has = |at: Square, role: Role| board.get(at) == Some(Piece::new(role, by));
    // Pawns attack forwards, so the attacker is a rank behind the square
    let pawn = [-1, 1].iter().filter_map(|&files| square.offset(files, -by.forward())).any(|at| has(at, Role::Pawn));
    let slider = |rays: &[Vec<Square>], role: Role| {
        rays.iter().any(|ray| {
            ray.iter()
                .find_map(|&at| board.get(at))
                .is_some_and(|piece| piece.color == by && (piece.role == role || piece.role == Role::Queen))
        })
    };
    pawn || t.knight[square.index()].iter().any(|&at| has(at, Role::Knight))
        || t.king[square.index()].iter().any(|&at| has(at, Role::King))
        || slider(&t.rook[square.index()], Role::Rook)
        || slider(&t.bishop[square.index()], Role::Bishop)
}

/// Whether the side's king is attacked; a side without a king never is
fn in_check(board: &Board, color: Color) -> bool {
    board.find(Piece::new(Role::King, color)).is_some_and(|king| is_attacked(board, king, color.opposite()))
}

/// A destination of a piece, with the square it sorts by (castling sorts by the rook's square)
struct Destination {
    to: Square,
    key: Square,
}

/// A legal position
#[derive(Clone, Debug, PartialEq, Eq)]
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
    pub halfmoves: u32,
    /// The number of the move, from 1, going up after Black's
    pub fullmoves: u32,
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
        let board = &setup.board;
        if board.pieces().next().is_none() {
            return Some(IllegalSetup::Empty);
        }
        if [Color::White, Color::Black].iter().any(|&color| board.count(Piece::new(Role::King, color)) != 1) {
            return Some(IllegalSetup::Kings);
        }
        if in_check(board, setup.turn.opposite()) {
            return Some(IllegalSetup::OppositeCheck);
        }
        if board.pieces().any(|(square, piece)| piece.role == Role::Pawn && (square.rank() == 0 || square.rank() == 7))
        {
            return Some(IllegalSetup::PawnsOnBackrank);
        }
        None
    }

    /// The position, without castling rights or an en passant square the board can't have
    ///
    /// # Errors
    ///
    /// If the setup isn't a legal position
    pub fn from_setup(setup: &Setup) -> Result<Self, IllegalSetup> {
        if let Some(reason) = Self::validate(setup) {
            return Err(reason);
        }
        let board = &setup.board;
        let mut castling = 0;
        for color in [Color::White, Color::Black] {
            let (king_side, queen_side) = rights(color);
            let rank = color.back_rank();
            let has = |file, role| board.get(Square::at(file, rank)) == Some(Piece::new(role, color));
            for (right, rook) in [(king_side, 7), (queen_side, 0)] {
                if setup.castling & right != 0 && has(4, Role::King) && has(rook, Role::Rook) {
                    castling |= right;
                }
            }
        }
        // On the square behind a pawn that has just moved two squares
        let forward = setup.turn.forward();
        let ep_square = setup.ep_square.filter(|&ep| {
            let pawn = Piece::new(Role::Pawn, setup.turn.opposite());
            ep.rank() == (if setup.turn == Color::White { 5 } else { 2 })
                && board.get(ep).is_none()
                && ep.offset(0, -forward).is_some_and(|at| board.get(at) == Some(pawn))
                && ep.offset(0, forward).is_some_and(|at| board.get(at).is_none())
        });
        Ok(Self {
            board: board.clone(),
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
        in_check(&self.board, self.turn)
    }

    /// Every legal move, by the square it is from, then the square it goes to (castling counts as going to the rook's
    /// square), with promotions queen first
    #[must_use]
    pub fn legal_moves(&self) -> Vec<Move> {
        let mut moves = Vec::new();
        let mut board = self.board.clone();
        let king = board.find(Piece::new(Role::King, self.turn));
        for (from, piece) in self.board.pieces().filter(|(_, piece)| piece.color == self.turn) {
            let king = if piece.role == Role::King { None } else { king };
            let mut dests = self.destinations(&mut board, from, piece, king);
            dests.sort_by_key(|dest| dest.key);
            for Destination { to, .. } in dests {
                if piece.role == Role::Pawn && to.rank() == self.turn.opposite().back_rank() {
                    moves.extend(PROMOTIONS.map(|promotion| Move { from, to, promotion: Some(promotion) }));
                } else {
                    moves.push(Move::new(from, to));
                }
            }
        }
        moves
    }

    /// Where a piece can go without leaving its king in check. `board` is the position's, to try the moves on, and
    /// `king` the king's square, or None to follow the piece (the king itself)
    fn destinations(&self, board: &mut Board, from: Square, piece: Piece, king: Option<Square>) -> Vec<Destination> {
        let t = tables();
        let us = self.turn;
        let mut dests = Vec::new();
        // Tried on the board and taken back
        let mut add = |board: &mut Board, to: Square, captured: Square, key: Square| {
            let taken = board.take(captured);
            let target = board.get(to);
            board.set(to, board.get(from));
            board.set(from, None);
            let safe = !is_attacked(board, king.unwrap_or(to), us.opposite());
            board.set(from, Some(piece));
            board.set(to, target);
            board.set(captured, taken);
            if safe {
                dests.push(Destination { to, key });
            }
        };
        let theirs = |board: &Board, at: Square| board.get(at).is_some_and(|p| p.color != us);
        let free = |board: &Board, at: Square| board.get(at).is_none_or(|p| p.color != us);
        match piece.role {
            Role::Pawn => {
                let forward = us.forward();
                if let Some(one) = from.offset(0, forward).filter(|&at| board.get(at).is_none()) {
                    add(board, one, one, one);
                    let home = if us == Color::White { 1 } else { 6 };
                    if let Some(two) =
                        one.offset(0, forward).filter(|&at| from.rank() == home && board.get(at).is_none())
                    {
                        add(board, two, two, two);
                    }
                }
                for files in [-1, 1] {
                    let Some(to) = from.offset(files, forward) else { continue };
                    if theirs(board, to) {
                        add(board, to, to, to);
                    } else if Some(to) == self.ep_square
                        && let Some(captured) = to.offset(0, -forward)
                    {
                        add(board, to, captured, to);
                    }
                }
            }
            Role::Knight | Role::King => {
                let steps = if piece.role == Role::Knight { &t.knight } else { &t.king };
                for &to in &steps[from.index()] {
                    if free(board, to) {
                        add(board, to, to, to);
                    }
                }
                if piece.role == Role::King {
                    for (to, key) in self.castling_moves(board, from) {
                        add(board, to, to, key);
                    }
                }
            }
            Role::Bishop | Role::Rook | Role::Queen => {
                let rook = &t.rook[from.index()];
                let bishop = &t.bishop[from.index()];
                let rays: Vec<&Vec<Square>> = match piece.role {
                    Role::Bishop => bishop.iter().collect(),
                    Role::Rook => rook.iter().collect(),
                    _ => rook.iter().chain(bishop).collect(),
                };
                for ray in rays {
                    for &to in ray {
                        if !free(board, to) {
                            break;
                        }
                        add(board, to, to, to);
                        if board.get(to).is_some() {
                            break;
                        }
                    }
                }
            }
        }
        dests
    }

    /// The king's castling moves from `from`, before checking where it lands: each with the rook's square, as the move
    /// sorts by
    fn castling_moves(&self, board: &Board, from: Square) -> Vec<(Square, Square)> {
        let us = self.turn;
        let them = us.opposite();
        let rank = us.back_rank();
        let at = |file| Square::at(file, rank);
        if from != at(4) || is_attacked(board, from, them) {
            return Vec::new();
        }
        let rook = Some(Piece::new(Role::Rook, us));
        let empty = |files: &[u8]| files.iter().all(|&file| board.get(at(file)).is_none());
        let (king_side, queen_side) = rights(us);
        let mut out = Vec::new();
        // The king's side: f and g empty, and the king not passing through check on f
        if self.castling & king_side != 0
            && board.get(at(7)) == rook
            && empty(&[5, 6])
            && !is_attacked(board, at(5), them)
        {
            out.push((at(6), at(7)));
        }
        // The queen's side: b, c and d empty, and the king not passing through check on d
        if self.castling & queen_side != 0
            && board.get(at(0)) == rook
            && empty(&[1, 2, 3])
            && !is_attacked(board, at(3), them)
        {
            out.push((at(2), at(0)));
        }
        out
    }

    /// Whether a move is legal here
    #[must_use]
    pub fn is_legal(&self, mv: Move) -> bool {
        self.legal_moves().contains(&mv)
    }

    /// Plays a move, which must be legal
    pub fn play(&mut self, mv: Move) {
        let Move { from, to, promotion } = mv;
        let Some(piece) = self.board.take(from) else { return };
        let color = piece.color;
        let ep = self.ep_square.take();
        self.halfmoves += 1;
        if self.board.get(to).is_some() || piece.role == Role::Pawn {
            self.halfmoves = 0;
        }
        if piece.role == Role::Pawn {
            if Some(to) == ep
                && let Some(captured) = to.offset(0, -color.forward())
            {
                self.board.set(captured, None);
            } else if from.rank().abs_diff(to.rank()) == 2 {
                self.ep_square = from.offset(0, color.forward());
            }
        } else if piece.role == Role::King {
            let (king_side, queen_side) = rights(color);
            self.castling &= !(king_side | queen_side);
            // The rook jumps over the king
            let rank = from.rank();
            let rook = match (from.file(), to.file()) {
                (4, 6) => Some((7, 5)),
                (4, 2) => Some((0, 3)),
                _ => None,
            };
            if let Some((rook_from, rook_to)) = rook {
                let rook = self.board.take(Square::at(rook_from, rank));
                self.board.set(Square::at(rook_to, rank), rook);
            }
        }
        self.castling &= !(corner_rights(from) | corner_rights(to));
        self.board.set(to, Some(promotion.map_or(piece, |role| Piece::new(role, color))));
        if color == Color::Black {
            self.fullmoves += 1;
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
        let board = &self.board;
        let own = |role| board.count(Piece::new(role, color));
        if own(Role::Pawn) + own(Role::Rook) + own(Role::Queen) > 0 {
            return false;
        }
        if own(Role::Knight) > 0 {
            // A lone knight, against a king and only queens, can't mate
            return own(Role::Knight) + own(Role::Bishop) == 1
                && board.pieces().all(|(_, p)| p.color == color || matches!(p.role, Role::King | Role::Queen));
        }
        if own(Role::Bishop) > 0 {
            // Bishops all on one colour, with no pawns or knights on the board at all
            let mut shades = board.pieces().filter(|(_, p)| p.role == Role::Bishop).map(|(square, _)| square.is_dark());
            let first = shades.next();
            return shades.all(|dark| Some(dark) == first)
                && board.pieces().all(|(_, p)| !matches!(p.role, Role::Pawn | Role::Knight));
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
        let pawn = Some(Piece::new(Role::Pawn, self.turn));
        self.legal_moves().iter().any(|mv| mv.to == ep && self.board.get(mv.from) == pawn).then_some(ep)
    }

    /// The position without the move counters, which differ between move orders that reach it
    #[must_use]
    pub fn key(&self) -> PositionKey {
        PositionKey {
            board: self.board.clone(),
            turn: self.turn,
            castling: self.castling,
            ep_square: self.legal_ep_square(),
        }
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
    let board = Board::from_fen(fields.first().copied().unwrap_or(""));
    let turn = fields.get(1).copied().unwrap_or("w");
    let castling = fields.get(2).copied().unwrap_or("-");
    let ep = fields.get(3).copied().unwrap_or("-");
    let halfmoves = fields.get(4).map_or(Some(0), |text| text.parse::<u32>().ok());
    let fullmoves = fields.get(5).map_or(Some(1), |text| text.parse::<u32>().ok()).filter(|&n| n >= 1);
    let ep_square = if ep == "-" { None } else { Square::parse(ep) };
    let (Some(board), Some(halfmoves), Some(fullmoves)) = (board, halfmoves, fullmoves) else { return Err(error()) };
    if (turn != "w" && turn != "b")
        || !valid_castling(castling)
        || (ep != "-" && ep_square.is_none())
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
        halfmoves,
        fullmoves,
    })
}

/// A setup as FEN
#[must_use]
pub fn make_fen(setup: &Setup) -> String {
    let castling: String =
        CASTLING_LETTERS.iter().filter(|&&(right, _)| setup.castling & right != 0).map(|&(_, letter)| letter).collect();
    [
        setup.board.fen(),
        (if setup.turn == Color::White { "w" } else { "b" }).to_string(),
        if castling.is_empty() { "-".to_string() } else { castling },
        setup.ep_square.map_or_else(|| "-".to_string(), |square| square.to_string()),
        setup.halfmoves.to_string(),
        setup.fullmoves.to_string(),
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
        let square = |name| Square::parse(name).unwrap();
        for mv in [
            Move::new(square("e2"), square("e4")),
            Move { from: square("e7"), to: square("e8"), promotion: Some(Role::Knight) },
        ] {
            assert_eq!(Move::decode(mv.encode()), mv);
        }
    }
}
