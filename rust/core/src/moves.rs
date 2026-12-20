//! The moves and replies from a position, with the squares each changes, for the Bayesian tracker.

use crate::board::{Role, Square, make_square};
use crate::labels::piece_to_label;
use crate::position::{Move, Position};
use crate::san::{make_san, make_uci};

/// The squares a move (or a move and its reply) changes, and the label each ends with
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SquaresData {
    /// The squares left empty
    pub from: Vec<Square>,
    /// The squares filled, in step with `targets`
    pub to: Vec<Square>,
    /// The label each of `to` ends with
    pub targets: Vec<u8>,
}

/// One move: its UCI, which tells moves apart, and its squares
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MovesData {
    /// The move in UCI
    pub uci: String,
    /// The squares it changes
    pub squares: SquaresData,
}

/// A first move, with its SAN, and a reply to it with what the two change together.
///
/// Replies have no SAN, as working it out for every reply was most of the time spent making the pairs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MovesPair {
    /// The first move
    pub move1: MovesData,
    /// The first move in SAN
    pub san1: String,
    /// The reply, or None for the first move alone
    pub move2: Option<MovesData>,
    /// What the move and the reply change together, with the reply
    pub moves: Option<SquaresData>,
}

fn get_data(pos: &Position, mv: Move) -> MovesData {
    let mut from = vec![mv.from];
    let mut to = vec![mv.to];
    let piece = pos.board.get(mv.from);
    let target_role = mv.promotion.or_else(|| piece.map(|(role, _)| role)).unwrap_or(Role::Pawn);
    let mut targets = vec![piece_to_label(target_role, pos.turn)];
    let role = piece.map(|(role, _)| role);

    if role == Some(Role::King) && (i16::from(mv.to) - i16::from(mv.from)).abs() == 2 {
        // The rook's squares when castling
        let rook = match make_square(mv.to).as_str() {
            "g1" => Some((7, 5, piece_to_label(Role::Rook, crate::Color::White))),
            "c1" => Some((0, 3, piece_to_label(Role::Rook, crate::Color::White))),
            "g8" => Some((63, 61, piece_to_label(Role::Rook, crate::Color::Black))),
            "c8" => Some((56, 59, piece_to_label(Role::Rook, crate::Color::Black))),
            _ => None,
        };
        if let Some((rook_from, rook_to, label)) = rook {
            from.push(rook_from);
            to.push(rook_to);
            targets.push(label);
        }
    } else if role == Some(Role::Pawn) && mv.to != mv.from && pos.board.get(mv.to).is_none() && mv.from % 8 != mv.to % 8
    {
        // En passant: the captured pawn's square
        from.push(mv.to % 8 + (mv.from / 8) * 8);
    }
    MovesData { uci: make_uci(mv), squares: SquaresData { from, to, targets } }
}

/// Both moves' squares, dropping the first's that the reply reuses
fn combine_data(move1: &SquaresData, move2: &SquaresData) -> SquaresData {
    let bad: Vec<Square> = move2.from.iter().chain(move2.to.iter()).copied().collect();
    let mut from: Vec<Square> = move1.from.iter().copied().filter(|s| !bad.contains(s)).collect();
    let mut to = Vec::new();
    let mut targets = Vec::new();
    for (i, &square) in move1.to.iter().enumerate() {
        if bad.contains(&square) {
            continue;
        }
        to.push(square);
        targets.push(move1.targets[i]);
    }
    from.extend_from_slice(&move2.from);
    to.extend_from_slice(&move2.to);
    targets.extend_from_slice(&move2.targets);
    SquaresData { from, to, targets }
}

/// Each legal move from the position paired with each legal reply, or alone when it has none
#[must_use]
pub fn get_moves_pairs(position: &Position) -> Vec<MovesPair> {
    let mut pairs = Vec::new();
    for move1 in position.legal_moves() {
        let data1 = get_data(position, move1);
        // Only first moves are shown, so only they need SAN
        let san1 = make_san(position, move1);
        let mut pos2 = position.clone();
        pos2.play(move1);
        let replies = pos2.legal_moves();
        if replies.is_empty() {
            pairs.push(MovesPair { move1: data1, san1, move2: None, moves: None });
            continue;
        }
        for move2 in replies {
            let data2 = get_data(&pos2, move2);
            let moves = combine_data(&data1.squares, &data2.squares);
            pairs.push(MovesPair { move1: data1.clone(), san1: san1.clone(), move2: Some(data2), moves: Some(moves) });
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::START_FEN;
    use crate::game_board::make_board;
    use crate::labels::letter_to_label;

    fn sq(name: &str) -> Square {
        crate::board::parse_square(name).unwrap()
    }

    fn label(letter: char) -> u8 {
        letter_to_label(letter).unwrap()
    }

    fn pairs_for(fen: &str) -> Vec<MovesPair> {
        get_moves_pairs(&Position::from_fen(fen).unwrap())
    }

    fn first_move(fen: &str, san: &str) -> MovesPair {
        pairs_for(fen).into_iter().find(|p| p.san1 == san).unwrap()
    }

    #[test]
    fn pairs_every_first_move_with_every_reply() {
        let pairs = pairs_for(START_FEN);
        assert_eq!(pairs.len(), 400);
        assert!(pairs.iter().all(|p| p.move2.is_some()));
    }

    #[test]
    fn combines_both_moves_dropping_squares_the_reply_reuses() {
        let pair = pairs_for(START_FEN)
            .into_iter()
            .find(|p| p.san1 == "e4" && p.move2.as_ref().is_some_and(|m| m.uci == "d7d5"))
            .unwrap();
        assert_eq!(
            pair.moves,
            Some(SquaresData {
                from: vec![sq("e2"), sq("d7")],
                to: vec![sq("e4"), sq("d5")],
                targets: vec![label('P'), label('p')]
            })
        );
    }

    #[test]
    fn includes_the_rook_squares_when_castling() {
        let pair = first_move("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "O-O");
        assert_eq!(pair.move1.uci, "e1g1");
        assert_eq!(
            pair.move1.squares,
            SquaresData {
                from: vec![sq("e1"), sq("h1")],
                to: vec![sq("g1"), sq("f1")],
                targets: vec![label('K'), label('R')]
            }
        );
    }

    #[test]
    fn includes_the_captured_pawn_for_en_passant() {
        assert_eq!(
            first_move("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "exd6").move1.squares.from,
            vec![sq("e5"), sq("d5")]
        );
    }

    #[test]
    fn targets_the_promoted_piece() {
        let fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1";
        let queen = first_move(fen, "a8=Q+");
        assert_eq!((queen.move1.uci.as_str(), queen.move1.squares.targets.clone()), ("a7a8q", vec![label('Q')]));
        let knight = first_move(fen, "a8=N");
        assert_eq!((knight.move1.uci.as_str(), knight.move1.squares.targets.clone()), ("a7a8n", vec![label('N')]));
    }

    #[test]
    fn names_each_reply_as_the_next_position_names_that_move() {
        let fen = "r3k2r/1P6/8/8/8/8/8/R3K2R b KQkq - 0 1";
        let mut board = make_board("", fen).unwrap();
        let mut replies: Vec<String> = get_moves_pairs(board.position())
            .into_iter()
            .filter(|p| p.san1 == "Kd8")
            .map(|p| p.move2.unwrap().uci)
            .collect();
        board.play_san("Kd8");
        let mut firsts: Vec<String> = get_moves_pairs(board.position()).into_iter().map(|p| p.move1.uci).collect();
        replies.sort();
        replies.dedup();
        firsts.sort();
        firsts.dedup();
        assert_eq!(replies, firsts);
        assert!(firsts.contains(&"e1g1".to_string()));
        assert!(firsts.contains(&"b7b8q".to_string()));
    }

    #[test]
    fn leaves_the_reply_empty_when_the_first_move_ends_the_game() {
        let mate = first_move("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "Ra8#");
        assert_eq!((mate.move2, mate.moves), (None, None));
    }
}
