//! PGN move text: reading the SAN from it, and writing a game.

use crate::board::Color;
use crate::js;
use crate::position::Outcome;

/// Replaces each match of `open` ... `close` (with no `close` between) by a space, as /\{[^}]*\}/g does
fn strip_spans(text: &str, open: char, close: char, stop_at_line: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.char_indices();
    while let Some((i, c)) = chars.next() {
        if c != open {
            out.push(c);
            continue;
        }
        let rest = &text[i + c.len_utf8()..];
        if stop_at_line {
            // ;[^\n]* always matches, up to the end of the line
            let end = rest.find('\n').unwrap_or(rest.len());
            out.push(' ');
            let skip = rest[..end].chars().count();
            for _ in 0..skip {
                chars.next();
            }
        } else if let Some(end) = rest.find(close) {
            out.push(' ');
            let skip = rest[..end].chars().count() + 1;
            for _ in 0..skip {
                chars.next();
            }
        } else {
            // No closing brace after this one, so none after any later one either
            out.push_str(&text[i..]);
            break;
        }
    }
    out
}

/// One pass of /\([^()]*\)/g: each innermost variation replaced by a space
fn strip_variations(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '(' {
            let mut j = i + 1;
            while j < chars.len() && chars[j] != '(' && chars[j] != ')' {
                j += 1;
            }
            if j < chars.len() && chars[j] == ')' {
                out.push(' ');
                i = j + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// The SAN in PGN move text, e.g. "1. e4 e5 2. Nf3" or "1...e5", skipping move numbers, comments, variations, NAGs
/// and the result
#[must_use]
pub fn parse_move_text(text: &str) -> Vec<String> {
    let mut stripped = strip_spans(&strip_spans(text, '{', '}', false), ';', '\n', true);
    loop {
        let next = strip_variations(&stripped);
        if next == stripped {
            break;
        }
        stripped = next;
    }
    let mut sans = Vec::new();
    for token in stripped.split_whitespace() {
        // /^\d+\.+/: move numbers, only with at least one digit and one dot
        let digits = token.chars().take_while(char::is_ascii_digit).count();
        let dots = token[digits..].chars().take_while(|&c| c == '.').count();
        let mv = if digits > 0 && dots > 0 { &token[digits + dots..] } else { token };
        let nag = mv.len() > 1 && mv.starts_with('$') && mv[1..].chars().all(|c| c.is_ascii_digit());
        if mv.is_empty() || nag || ["*", "1-0", "0-1", "1/2-1/2"].contains(&mv) {
            continue;
        }
        sans.push(mv.to_string());
    }
    sans
}

/// The result tag of an outcome: "*" while the game goes on
#[must_use]
pub const fn make_outcome(outcome: Option<Outcome>) -> &'static str {
    match outcome {
        None => "*",
        Some(Outcome { winner: None }) => "1/2-1/2",
        Some(Outcome { winner: Some(Color::White) }) => "1-0",
        Some(Outcome { winner: Some(Color::Black) }) => "0-1",
    }
}

/// Seconds as H:MM:SS, for [%emt] and [%clk]
#[must_use]
pub fn make_clock(seconds: f64) -> String {
    let whole = js::max(0.0, js::round(seconds));
    let pad = |n: f64| format!("{:0>2}", js::int_string(n));
    format!("{}:{}:{}", js::int_string((whole / 3600.0).floor()), pad((whole / 60.0).floor() % 60.0), pad(whole % 60.0))
}

/// A move as a PGN writes it
pub struct PgnMove {
    /// The move in SAN
    pub san: String,
    /// A comment after the move, without braces
    pub comment: Option<String>,
}

/// A PGN: the tags in order, a blank line, then the moves numbered from `fullmoves` with `turn` to play first, and the
/// result
#[must_use]
pub fn write_pgn(headers: &[(String, String)], moves: &[PgnMove], turn: Color, fullmoves: f64, result: &str) -> String {
    let lines: Vec<String> = headers
        .iter()
        .map(|(key, value)| format!("[{key} \"{}\"]", value.replace('\\', "\\\\").replace('"', "\\\"")))
        .collect();
    let mut tokens: Vec<String> = Vec::new();
    let mut white = turn == Color::White;
    let mut number = fullmoves;
    for (index, mv) in moves.iter().enumerate() {
        if white {
            tokens.push(format!("{}.", js::int_string(number)));
        } else if index == 0 {
            tokens.push(format!("{}...", js::int_string(number)));
        }
        tokens.push(mv.san.clone());
        if let Some(comment) = &mv.comment {
            tokens.push(format!("{{ {comment} }}"));
        }
        if !white {
            number += 1.0;
        }
        white = !white;
    }
    tokens.push(result.to_string());
    format!("{}\n\n{}\n", lines.join("\n"), tokens.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_san_from_move_text() {
        assert_eq!(
            parse_move_text("1. e4 e5 2.Nf3 {a comment} (2. Nc3 (2. f4)) Nc6 $1 3... Bb5 *"),
            ["e4", "e5", "Nf3", "Nc6", "Bb5"]
        );
        assert_eq!(parse_move_text("1... e5 2. Nf3 1-0"), ["e5", "Nf3"]);
        assert_eq!(parse_move_text(""), [] as [std::string::String; 0]);
        assert_eq!(parse_move_text("1. e4 ; a comment\ne5"), ["e4", "e5"]);
        assert_eq!(parse_move_text("1. e4 { unclosed e5"), ["e4", "{", "unclosed", "e5"]);
    }

    #[test]
    fn writes_whole_seconds() {
        assert_eq!(make_clock(4.4), "0:00:04");
        assert_eq!(make_clock(3725.0), "1:02:05");
        assert_eq!(make_clock(-3.0), "0:00:00");
    }
}
