//! A game from its start position, keeping the moves played so they can be numbered and undone.

use crate::board::Color;
use crate::js;
use crate::pgn::parse_move_text;
use crate::position::{Move, Position, PositionError, parse_fen};
use crate::san::{make_san, make_uci, parse_san, parse_uci};

#[derive(Clone, Debug)]
pub struct HistoryEntry {
    pub mv: Move,
    pub san: String,
}

#[derive(Clone, Debug)]
pub struct GameBoard {
    pub start: String,
    pub history: Vec<HistoryEntry>,
    position: Position,
}

impl GameBoard {
    pub fn new(start: &str) -> Result<GameBoard, PositionError> {
        Ok(GameBoard { start: start.to_string(), history: Vec::new(), position: Position::from_fen(start)? })
    }

    pub fn position(&self) -> &Position {
        &self.position
    }

    pub fn fen(&self) -> String {
        self.position.fen()
    }

    /// The last move in UCI, or "" before any move
    pub fn last_move(&self) -> String {
        self.history.last().map_or(String::new(), |entry| make_uci(entry.mv))
    }

    /// Numbered SAN from the start position, e.g. "1... e5 2. Nf3"
    pub fn moves(&self) -> String {
        let mut pos = Position::from_fen(&self.start).expect("the start position was read before");
        let mut text = String::new();
        for (index, entry) in self.history.iter().enumerate() {
            if pos.turn == Color::White {
                text.push_str(&format!("{}. ", js::int_string(pos.fullmoves)));
            } else if index == 0 {
                text.push_str(&format!("{}... ", js::int_string(pos.fullmoves)));
            }
            text.push_str(&entry.san);
            text.push(' ');
            pos.play(entry.mv);
        }
        text.trim().to_string()
    }

    /// The move, or None if it is not legal here
    pub fn play_san(&mut self, san: &str) -> Option<Move> {
        let mv = parse_san(&self.position, san)?;
        Some(self.play(mv, san.to_string()))
    }

    pub fn play_uci(&mut self, uci: &str) -> Option<Move> {
        let mv = parse_uci(uci)?;
        if !self.position.is_legal(mv) {
            return None;
        }
        let san = make_san(&self.position, mv);
        Some(self.play(mv, san))
    }

    pub fn undo(&mut self) {
        if self.history.pop().is_none() {
            return;
        }
        self.position = Position::from_fen(&self.start).expect("the start position was read before");
        for entry in &self.history {
            self.position.play(entry.mv);
        }
    }

    fn play(&mut self, mv: Move, san: String) -> Move {
        self.history.push(HistoryEntry { mv, san });
        self.position.play(mv);
        mv
    }

    /// The last one or two moves, numbered from the start position, e.g. "3...Nc6 4.Bb5"
    pub fn move_text(&self) -> String {
        let setup = parse_fen(&self.start).expect("the start position was read before");
        let initial_ply = (setup.fullmoves - 1.0) * 2.0 + if setup.turn == Color::White { 0.0 } else { 1.0 };
        let first_index = self.history.len().saturating_sub(2);
        self.history[first_index..]
            .iter()
            .enumerate()
            .map(|(offset, entry)| {
                let ply = initial_ply + (first_index + offset) as f64;
                let number = js::int_string((ply / 2.0).floor() + 1.0);
                if ply % 2.0 == 0.0 {
                    format!("{number}.{}", entry.san)
                } else if offset == 0 {
                    format!("{number}...{}", entry.san)
                } else {
                    entry.san.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// The board for a game's start position and moves (numbered SAN, as a Game keeps them). Moves that are not legal are
/// skipped.
pub fn make_board(moves: &str, start: &str) -> Result<GameBoard, PositionError> {
    let mut board = GameBoard::new(start)?;
    for san in parse_move_text(moves) {
        board.play_san(&san);
    }
    Ok(board)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::START_FEN;

    #[test]
    fn numbers_moves_from_the_start() {
        let board = make_board("1. e4 e5 2. Nf3", START_FEN).unwrap();
        assert_eq!(board.moves(), "1. e4 e5 2. Nf3");
        assert_eq!(board.last_move(), "g1f3");
        assert_eq!(board.move_text(), "1...e5 2.Nf3");
        let black = make_board("1... e5 2. Nf3", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert_eq!(black.moves(), "1... e5 2. Nf3");
    }

    #[test]
    fn undoes_the_last_move() {
        let mut board = make_board("1. e4 e5 2. Nf3", START_FEN).unwrap();
        board.undo();
        assert_eq!(board.fen(), "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");
    }
}
