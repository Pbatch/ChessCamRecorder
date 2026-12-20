//! Moves as UCI and SAN.

use crate::board::{FILE_NAMES, Role, make_square, parse_square, role_of, square_file, square_rank};
use crate::position::{Move, Position};

/// e.g. e2e4, e7e8q, e1g1 for castling
#[must_use]
pub fn make_uci(mv: Move) -> String {
    let mut uci = make_square(mv.from) + &make_square(mv.to);
    if let Some(promotion) = mv.promotion {
        uci.push_str(&promotion.letter().to_lowercase());
    }
    uci
}

/// A move from UCI, as /^([a-h][1-8])([a-h][1-8])([nbrq])?$/ reads it
#[must_use]
pub fn parse_uci(uci: &str) -> Option<Move> {
    if !(uci.len() == 4 || uci.len() == 5) || !uci.is_ascii() {
        return None;
    }
    let from = parse_square(&uci[0..2])?;
    let to = parse_square(&uci[2..4])?;
    let promotion = match uci.as_bytes().get(4) {
        None => None,
        Some(b'n') => Some(Role::Knight),
        Some(b'b') => Some(Role::Bishop),
        Some(b'r') => Some(Role::Rook),
        Some(b'q') => Some(Role::Queen),
        Some(_) => return None,
    };
    Some(Move { from, to, promotion })
}

/// The move in SAN, e.g. Nbd7, exd5, O-O, e8=Q+, Qh4#. The move must be legal.
#[must_use]
pub fn make_san(pos: &Position, mv: Move) -> String {
    let squares = &pos.board.squares;
    let piece = squares[mv.from as usize];
    let role = role_of(piece);
    let mut san: String;
    if role == Role::King && (i16::from(mv.to) - i16::from(mv.from)).abs() == 2 {
        san = (if mv.to > mv.from { "O-O" } else { "O-O-O" }).to_string();
    } else {
        let capture =
            squares[mv.to as usize] != 0 || (role == Role::Pawn && square_file(mv.from) != square_file(mv.to));
        if role == Role::Pawn {
            san =
                if capture { format!("{}x", FILE_NAMES[square_file(mv.from) as usize] as char) } else { String::new() };
        } else {
            san = role.letter().to_string();
            // Other pieces of the same kind that could go to the same square
            let others: Vec<Move> = pos
                .legal_moves()
                .into_iter()
                .filter(|m| m.to == mv.to && m.from != mv.from && squares[m.from as usize] == piece)
                .collect();
            if !others.is_empty() {
                let same_rank = others.iter().any(|m| square_rank(m.from) == square_rank(mv.from));
                let same_file = others.iter().any(|m| square_file(m.from) == square_file(mv.from));
                if same_rank || !same_file {
                    san.push(FILE_NAMES[square_file(mv.from) as usize] as char);
                }
                if same_file {
                    san.push((b'1' + square_rank(mv.from)) as char);
                }
            }
            if capture {
                san.push('x');
            }
        }
        san.push_str(&make_square(mv.to));
        if let Some(promotion) = mv.promotion {
            san.push('=');
            san.push_str(promotion.letter());
        }
    }
    let mut after = pos.clone();
    after.play(mv);
    if after.is_check() {
        san.push(if after.legal_moves().is_empty() { '#' } else { '+' });
    }
    san
}

/// The parts of SAN text, as /^([NBRQK])?([a-h])?([1-8])?[-x]?([a-h][1-8])(?:=?([`NBRQnbrq`]))?$/ captures them: the
/// first match a backtracking engine finds, trying each optional part before going without it
struct SanParts {
    role: Option<char>,
    file: Option<u8>,
    rank: Option<u8>,
    to: u8,
    promotion: Option<char>,
}

#[expect(clippy::many_single_char_names, reason = "i, j, k, ... mark where each part of the SAN starts")]
fn match_san(text: &str) -> Option<SanParts> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    for take_role in [true, false] {
        let mut i = 0;
        let role = if take_role {
            match chars.first() {
                Some(&c) if "NBRQK".contains(c) => {
                    i += 1;
                    Some(c)
                }
                _ => continue,
            }
        } else {
            None
        };
        for take_file in [true, false] {
            let mut j = i;
            let file = if take_file {
                match chars.get(j) {
                    Some(&c) if ('a'..='h').contains(&c) => {
                        j += 1;
                        Some(c as u8 - b'a')
                    }
                    _ => continue,
                }
            } else {
                None
            };
            for take_rank in [true, false] {
                let mut k = j;
                let rank = if take_rank {
                    match chars.get(k) {
                        Some(&c) if ('1'..='8').contains(&c) => {
                            k += 1;
                            Some(c as u8 - b'1')
                        }
                        _ => continue,
                    }
                } else {
                    None
                };
                for take_separator in [true, false] {
                    let mut l = k;
                    if take_separator {
                        match chars.get(l) {
                            Some('-' | 'x') => l += 1,
                            _ => continue,
                        }
                    }
                    let (Some(&f), Some(&r)) = (chars.get(l), chars.get(l + 1)) else { continue };
                    if !('a'..='h').contains(&f) || !('1'..='8').contains(&r) {
                        continue;
                    }
                    let to = (f as u8 - b'a') + 8 * (r as u8 - b'1');
                    let m = l + 2;
                    // (?:=?([NBRQnbrq]))? then the end: the group first (with = first), then without it
                    let mut promotions: Vec<(usize, Option<char>)> = Vec::new();
                    if chars.get(m) == Some(&'=')
                        && let Some(&c) = chars.get(m + 1)
                        && "NBRQnbrq".contains(c)
                    {
                        promotions.push((m + 2, Some(c)));
                    }
                    if let Some(&c) = chars.get(m)
                        && "NBRQnbrq".contains(c)
                    {
                        promotions.push((m + 1, Some(c)));
                    }
                    promotions.push((m, None));
                    for (end, promotion) in promotions {
                        if end == n {
                            return Some(SanParts { role, file, rank, to, promotion });
                        }
                    }
                }
            }
        }
    }
    None
}

/// The legal move a SAN names, or None if it names none or more than one. Accepts O-O and 0-0, and check and
/// annotation marks.
#[must_use]
pub fn parse_san(pos: &Position, san: &str) -> Option<Move> {
    let text = san.trim_end_matches(['+', '#', '!', '?']);
    let legal = pos.legal_moves();
    let squares = &pos.board.squares;
    let castle: i16 = match text {
        "O-O" | "0-0" => 2,
        "O-O-O" | "0-0-0" => -2,
        _ => 0,
    };
    if castle != 0 {
        return legal.into_iter().find(|m| {
            role_of(squares[m.from as usize]) == Role::King && i16::from(m.to) - i16::from(m.from) == castle
        });
    }
    let parts = match_san(text)?;
    let role = match parts.role {
        None => Role::Pawn,
        Some(letter) => Role::from_letter(letter)?,
    };
    let promotion = match parts.promotion.map(Role::from_letter) {
        None => None,
        Some(role) => Some(role?),
    };
    let to = parts.to;
    let candidates: Vec<Move> = legal
        .into_iter()
        .filter(|m| {
            m.to == to
                && squares[m.from as usize] != 0
                && role_of(squares[m.from as usize]) == role
                && m.promotion == promotion
                // A pawn's move names its file only when it captures
                && parts.file.map_or_else(
                    || role != Role::Pawn || square_file(m.from) == square_file(to),
                    |file| square_file(m.from) == file,
                )
                && parts.rank.is_none_or(|rank| square_rank(m.from) == rank)
                // Castling is only written O-O, never as the king's move
                && !(role == Role::King && (i16::from(m.to) - i16::from(m.from)).abs() == 2)
        })
        .collect();
    if candidates.len() == 1 { Some(candidates[0]) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uci(text: &str) -> Move {
        parse_uci(text).unwrap()
    }

    #[test]
    fn disambiguates_by_file_then_rank_then_both() {
        let pos = Position::from_fen("4k3/8/8/8/8/1N3N2/8/1N2K1N1 w - - 0 1").unwrap();
        assert_eq!(make_san(&pos, uci("b1d2")), "N1d2");
        assert_eq!(make_san(&pos, uci("f3d2")), "Nfd2");
        assert_eq!(make_san(&pos, uci("b3d2")), "Nb3d2");
        assert_eq!(make_san(&pos, uci("b3a5")), "Na5");
    }

    #[test]
    fn reads_loose_san() {
        let pos = Position::default_position();
        assert_eq!(parse_san(&pos, "Nf3!?"), parse_uci("g1f3"));
        assert_eq!(parse_san(&pos, "e2"), None);
        assert_eq!(parse_san(&pos, "Nd2"), None);
        assert_eq!(parse_san(&pos, "e4"), parse_uci("e2e4"));
        assert_eq!(parse_san(&pos, "Ng1f3"), parse_uci("g1f3"));
        let castle = Position::from_fen("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
        assert_eq!(parse_san(&castle, "0-0"), parse_uci("e1g1"));
        assert_eq!(parse_san(&castle, "O-O-O+"), parse_uci("e1c1"));
        assert_eq!(parse_san(&castle, "Kg1"), None);
        let promote = Position::from_fen("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(parse_san(&promote, "b8"), None);
        assert_eq!(parse_san(&promote, "b8=Q"), parse_uci("b7b8q"));
        assert_eq!(parse_san(&promote, "b8n"), parse_uci("b7b8n"));
    }

    #[test]
    fn refuses_bad_uci() {
        for text in ["zz", "e2e9", "e7e8k", "e2e4q4"] {
            assert_eq!(parse_uci(text), None);
        }
    }
}
