//! A game from its start position, keeping the moves played so they can be numbered and undone.

use crate::board::Color;
use crate::pgn::parse_move_text;
use crate::position::{Move, Position, PositionError};
use crate::san::{make_san, make_uci, parse_san, parse_uci};

/// A move played
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryEntry {
    /// The move
    pub mv: Move,
    /// The move in SAN
    pub san: String,
}

/// A game: its start position and the moves played from it
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameBoard {
    /// The start position, as FEN
    pub start: String,
    /// The moves played, in order
    pub history: Vec<HistoryEntry>,
    start_position: Position,
    position: Position,
}

impl Default for GameBoard {
    fn default() -> Self {
        let position = Position::default_position();
        Self { start: crate::START_FEN.to_string(), history: Vec::new(), start_position: position.clone(), position }
    }
}

impl GameBoard {
    /// A game with no moves yet from a FEN
    ///
    /// # Errors
    ///
    /// If the FEN can't be read or isn't a legal position
    pub fn new(start: &str) -> Result<Self, PositionError> {
        let position = Position::from_fen(start)?;
        Ok(Self { start: start.to_string(), history: Vec::new(), start_position: position.clone(), position })
    }

    /// The game from a start position and its moves as numbered SAN, e.g. "1. e4 e5 2. Nf3". Moves that are not legal
    /// are skipped.
    ///
    /// # Errors
    ///
    /// If the start FEN can't be read or isn't a legal position
    pub fn from_moves(start: &str, moves: &str) -> Result<Self, PositionError> {
        let mut board = Self::new(start)?;
        for san in parse_move_text(moves) {
            board.play_san(&san);
        }
        Ok(board)
    }

    /// The start position
    #[must_use]
    pub const fn start_position(&self) -> &Position {
        &self.start_position
    }

    /// The position after the moves
    #[must_use]
    pub const fn position(&self) -> &Position {
        &self.position
    }

    /// The position after the moves, as FEN
    #[must_use]
    pub fn fen(&self) -> String {
        self.position.fen()
    }

    /// The moves played, in order
    pub fn moves_played(&self) -> impl Iterator<Item = Move> + '_ {
        self.history.iter().map(|entry| entry.mv)
    }

    /// How many moves this game and another, from the same start, have in common from the start
    #[must_use]
    pub fn shared_moves(&self, other: &Self) -> usize {
        if self.start != other.start {
            return 0;
        }
        self.history.iter().zip(&other.history).take_while(|(a, b)| a.mv == b.mv).count()
    }

    /// The last move in UCI, or "" before any move
    #[must_use]
    pub fn last_move(&self) -> String {
        self.history.last().map_or(String::new(), |entry| make_uci(entry.mv))
    }

    /// Numbered SAN from the start position, e.g. "1... e5 2. Nf3"
    #[must_use]
    pub fn moves(&self) -> String {
        let mut text = String::new();
        let mut white = self.start_position.turn == Color::White;
        let mut number = self.start_position.fullmoves;
        for (index, entry) in self.history.iter().enumerate() {
            if white {
                text += &number.to_string();
                text += ". ";
            } else if index == 0 {
                text += &number.to_string();
                text += "... ";
            }
            text += &entry.san;
            text.push(' ');
            if !white {
                number += 1;
            }
            white = !white;
        }
        text.trim_end().to_string()
    }

    /// Plays a legal move
    pub fn play(&mut self, mv: Move) {
        let san = make_san(&self.position, mv);
        self.history.push(HistoryEntry { mv, san });
        self.position.play(mv);
    }

    /// The move, or None if it is not legal here
    pub fn play_san(&mut self, san: &str) -> Option<Move> {
        let mv = parse_san(&self.position, san)?;
        self.history.push(HistoryEntry { mv, san: san.to_string() });
        self.position.play(mv);
        Some(mv)
    }

    /// The move, or None if it is not legal here
    pub fn play_uci(&mut self, uci: &str) -> Option<Move> {
        let mv = parse_uci(uci).filter(|&mv| self.position.is_legal(mv))?;
        self.play(mv);
        Some(mv)
    }

    /// Takes back the last move, if any
    pub fn undo(&mut self) {
        if self.history.pop().is_none() {
            return;
        }
        self.position = self.start_position.clone();
        for entry in &self.history {
            self.position.play(entry.mv);
        }
    }

    /// The last one or two moves, numbered from the start position, e.g. "3...Nc6 4.Bb5"
    #[must_use]
    pub fn move_text(&self) -> String {
        let start = &self.start_position;
        let initial_ply = (start.fullmoves as usize - 1) * 2 + usize::from(start.turn == Color::Black);
        let first_index = self.history.len().saturating_sub(2);
        self.history[first_index..]
            .iter()
            .enumerate()
            .map(|(offset, entry)| {
                let ply = initial_ply + first_index + offset;
                let number = ply / 2 + 1;
                if ply.is_multiple_of(2) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::START_FEN;

    #[test]
    fn numbers_moves_from_the_start() {
        let board = GameBoard::from_moves(START_FEN, "1. e4 e5 2. Nf3").unwrap();
        assert_eq!(board.moves(), "1. e4 e5 2. Nf3");
        assert_eq!(board.last_move(), "g1f3");
        assert_eq!(board.move_text(), "1...e5 2.Nf3");
        let black =
            GameBoard::from_moves("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "1... e5 2. Nf3")
                .unwrap();
        assert_eq!(black.moves(), "1... e5 2. Nf3");
    }

    #[test]
    fn undoes_the_last_move() {
        let mut board = GameBoard::from_moves(START_FEN, "1. e4 e5 2. Nf3").unwrap();
        board.undo();
        assert_eq!(board.fen(), "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");
    }

    #[test]
    fn counts_the_moves_two_games_share() {
        let a = GameBoard::from_moves(START_FEN, "1. e4 e5 2. Nf3").unwrap();
        let b = GameBoard::from_moves(START_FEN, "1. e4 e5 2. Nc3").unwrap();
        assert_eq!(a.shared_moves(&b), 2);
        assert_eq!(a.shared_moves(&a), 3);
    }
}
