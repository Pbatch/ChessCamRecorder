//! The moves and replies from a position, with the squares each changes, for the Bayesian tracker.

use crate::board::Square;
use crate::labels::labels_of;
use crate::position::{Move, Position};

/// The squares that differ from the position the moves start from, each with the label it ends with
pub type Changes = Vec<(Square, u8)>;

/// A legal move, with what it changes, and each legal reply with what the two change together
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    /// The move
    pub mv: Move,
    /// What it changes
    pub changes: Changes,
    /// Each reply, with what the move and the reply change together
    pub replies: Vec<(Move, Changes)>,
}

/// The squares whose labels differ between two positions
fn changes(root: &[u8; 64], position: &Position) -> Changes {
    let labels = labels_of(&position.board);
    Square::all().filter(|s| labels[s.index()] != root[s.index()]).map(|s| (s, labels[s.index()])).collect()
}

/// Each legal move from the position, with its replies
#[must_use]
pub fn lines(position: &Position) -> Vec<Line> {
    let root = labels_of(&position.board);
    position
        .legal_moves()
        .into_iter()
        .map(|mv| {
            let mut after = position.clone();
            after.play(mv);
            let replies = after
                .legal_moves()
                .into_iter()
                .map(|reply| {
                    let mut end = after.clone();
                    end.play(reply);
                    (reply, changes(&root, &end))
                })
                .collect();
            Line { mv, changes: changes(&root, &after), replies }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::START_FEN;
    use crate::labels::{EMPTY, letter_to_label};
    use crate::san::{make_uci, parse_san};

    fn sq(name: &str) -> Square {
        Square::parse(name).unwrap()
    }

    fn label(letter: char) -> u8 {
        letter_to_label(letter).unwrap()
    }

    fn line(fen: &str, san: &str) -> Line {
        let position = Position::from_fen(fen).unwrap();
        let mv = parse_san(&position, san).unwrap();
        lines(&position).into_iter().find(|line| line.mv == mv).unwrap()
    }

    #[test]
    fn has_every_move_and_reply() {
        let lines = lines(&Position::from_fen(START_FEN).unwrap());
        assert_eq!(lines.len(), 20);
        assert!(lines.iter().all(|line| line.replies.len() == 20));
    }

    #[test]
    fn combines_a_move_and_its_reply() {
        let e4 = line(START_FEN, "e4");
        let d5 = e4.replies.iter().find(|(reply, _)| make_uci(*reply) == "d7d5").unwrap();
        assert_eq!(d5.1, vec![(sq("e2"), EMPTY), (sq("e4"), label('P')), (sq("d5"), label('p')), (sq("d7"), EMPTY)]);
    }

    #[test]
    fn includes_the_rook_when_castling() {
        let castle = line("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "O-O");
        assert_eq!(
            castle.changes,
            vec![(sq("e1"), EMPTY), (sq("f1"), label('R')), (sq("g1"), label('K')), (sq("h1"), EMPTY)]
        );
    }

    #[test]
    fn includes_the_captured_pawn_for_en_passant() {
        let changes = line("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "exd6").changes;
        assert_eq!(changes, vec![(sq("d5"), EMPTY), (sq("e5"), EMPTY), (sq("d6"), label('P'))]);
    }

    #[test]
    fn shows_the_promoted_piece() {
        let fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1";
        assert_eq!(line(fen, "a8=Q+").changes, vec![(sq("a7"), EMPTY), (sq("a8"), label('Q'))]);
        assert_eq!(line(fen, "a8=N").changes, vec![(sq("a7"), EMPTY), (sq("a8"), label('N'))]);
    }

    #[test]
    fn has_no_replies_after_checkmate() {
        assert_eq!(line("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "Ra8#").replies, []);
    }
}
