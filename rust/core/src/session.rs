//! The recorder's per-frame logic, without the camera, the model or a clock of its own.
//!
//! This is what each platform's recorder does with a frame the model has read. A port of recorder.ts's detectFrame, setGame and reset.
//!
//! The platform runs the loop: it calls `tick` often (the clock), and when a frame is due it notes `epoch()`, reads
//! `crop()` of the frame with the model, and passes the read to `on_read`. That may ask for the same frame to be read
//! again in a region (`Step::ReadAgain`), whose read goes to `on_reread` in its place, with the same epoch.

use crate::autocrop::AutoCrop;
use crate::bayesian::DEFAULT_BAYESIAN_OPTIONS;
use crate::beam::{BeamTracker, DEFAULT_BEAM_OPTIONS, TrackedGame, TrackedMove};
use crate::board::Color;
use crate::fit::{BoardFit, Roi, board_direction, fit_board, good_fit};
use crate::game::{Game, kept_times, make_pgn, update_times};
use crate::game_board::make_board;
use crate::model::{get_orientation, to_direction, to_update};
use crate::play::{DEFAULT_HOLD, DEFAULT_TAU, PlayOptions, PlayTracker, PlayWeights};
use crate::position::PositionError;
use crate::{START_FEN, js};

/// One frame's reading
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    /// A 64x13 state in square order (a1..h8)
    pub update: Vec<f64>,
    /// The direction of rank 8 in video pixels, if the model gives it
    pub direction: Option<[f64; 2]>,
    /// The board fitted to the squares' positions, if the model gives them and a board could be fitted
    pub fit: Option<BoardFit>,
}

impl Detection {
    /// The reading from the model's outputs for a read of `rect` of the video (in video pixels; the whole frame when
    /// no region was read): probabilities, and if the model gives them, where each square query looked and each
    /// square's position, all in FEN order (a8..h1)
    #[must_use]
    pub fn from_outputs(probs: &[f32], centroids: Option<&[f32]>, positions: Option<&[f32]>, rect: Roi) -> Self {
        Self {
            update: to_update(probs),
            direction: centroids.map(|c| to_direction(c, rect.width, rect.height)),
            fit: positions.and_then(|p| fit_board(p, rect)),
        }
    }
}

/// How a session reads the board
#[derive(Clone, Debug)]
pub struct SessionOptions {
    /// The start position as FEN
    pub start: String,
    /// Whether to time each move, for [%emt] in the PGN
    pub timed: bool,
    /// Play mode: only the user's move is read, once it is certain; the opponent's come with `set_game`
    pub play: bool,
    /// The side the user plays in play mode, or None for whichever side is to move
    pub color: Option<Color>,
    /// Whether the model gives the squares' positions, so the session can find the board itself
    pub locates: bool,
    /// The board's region of the video, in video pixels, or None to find it (with a model that locates)
    pub roi: Option<Roi>,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self { start: START_FEN.to_string(), timed: true, play: false, color: None, locates: true, roi: None }
    }
}

/// The moves to set, e.g. after a takeback, a new game or a move from an online opponent
#[derive(Clone, Debug, Default)]
pub struct GameChange {
    /// Numbered SAN from the start position
    pub moves: String,
    /// The start position, by default the game's
    pub start: Option<String>,
    /// Whether the last move is the online opponent's
    pub from_opponent: bool,
    /// The times to keep, if timed; by default the times of the moves the game still has
    pub times: Option<Vec<f64>>,
}

/// Something for the app to show
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The game changed. A later update may take back or replace recent moves, as the tracker corrects a misread.
    Update(Game),
    /// The region the session cropped to itself changed: None while it looks for the board in the whole frame
    Roi(Option<Roi>),
    /// The board's corners, clockwise from the region's top left, when the board turns
    Orientation([&'static str; 4]),
}

/// What became of a read
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// Dropped: it was read before the board was looked for afresh, or while paused
    Ignored,
    /// Read the same frame again in this region, and pass that read instead
    ReadAgain(Roi),
    /// Dropped: the model gave a probability that isn't finite, which would stay in the tracker's state for good
    NonFinite,
    /// Taken, with what to show
    Read(Vec<Event>),
}

enum Tracker {
    Beam(Box<BeamTracker>),
    Play(Box<PlayTracker>),
}

impl Tracker {
    fn update(&mut self, update: &[f64], now: f64, game: TrackedGame) -> Result<Option<TrackedMove>, PositionError> {
        match self {
            Self::Beam(tracker) => tracker.update(update, now, game),
            Self::Play(tracker) => tracker.update(update, now, game),
        }
    }
}

/// A recorder's game and trackers, fed one read at a time
#[expect(clippy::struct_excessive_bools, reason = "three settings from SessionOptions, and whether it is paused")]
pub struct Session {
    timed: bool,
    play: bool,
    color: Option<Color>,
    locates: bool,
    roi: Option<Roi>,
    game: Game,
    tracker: Tracker,
    auto_crop: AutoCrop,
    auto_roi: Option<Roi>,
    playing: bool,
    direction: Option<[f64; 2]>,
    orientation: Option<[&'static str; 4]>,
    /// Counts the times the board was looked for afresh, so a frame read before then is not used after
    epoch: u64,
    /// A clock that stops while paused, in ms. The tracker runs on it, so a pause neither counts as time for its
    /// settings nor uses up the time a move can still be corrected in, and moves are timed on it, from where it was
    /// when detection last started on a game without moves.
    play_clock: f64,
    last_tick: Option<f64>,
    record_start: f64,
}

impl Session {
    /// A session, paused: call `start()`
    ///
    /// # Errors
    ///
    /// If the start FEN can't be read or isn't a legal position
    pub fn new(options: &SessionOptions) -> Result<Self, PositionError> {
        make_board("", &options.start)?;
        Ok(Self {
            timed: options.timed,
            play: options.play,
            color: options.color,
            locates: options.locates,
            roi: options.roi,
            game: Game::new(&options.start),
            tracker: make_tracker(options.play, options.color),
            auto_crop: AutoCrop::new(),
            auto_roi: None,
            playing: false,
            direction: None,
            orientation: None,
            epoch: 0,
            play_clock: 0.0,
            last_tick: None,
            record_start: 0.0,
        })
    }

    /// The game so far
    #[must_use]
    pub const fn game(&self) -> &Game {
        &self.game
    }

    /// Whether it is reading the board, rather than paused
    #[must_use]
    pub const fn playing(&self) -> bool {
        self.playing
    }

    /// The play clock, in ms
    #[must_use]
    pub const fn clock(&self) -> f64 {
        self.play_clock
    }

    /// Starts or resumes reading the board. A pause counts as no time at all, for move times or for corrections.
    pub const fn start(&mut self) {
        self.playing = true;
    }

    /// Stops reading the board until `start()`
    pub const fn pause(&mut self) {
        self.playing = false;
    }

    /// Moves the play clock on to `now` (ms, any monotonic clock), at `rate` times real time (a video's playback
    /// rate). Call it often, and before each read.
    pub fn tick(&mut self, now: f64, rate: f64) {
        if self.playing {
            self.play_clock += (now - self.last_tick.unwrap_or(now)) * js::or(rate, 1.0);
            self.last_tick = Some(now);
        } else {
            self.last_tick = None;
            if self.game.last_move.is_empty() {
                self.record_start = self.play_clock;
            }
        }
    }

    /// Note it before each read, and pass it with the read
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The region to read, in video pixels: the one given, or the crop the session keeps; None for the whole frame
    #[must_use]
    pub const fn crop(&self) -> Option<Roi> {
        if self.auto() { self.auto_crop.roi } else { self.roi }
    }

    const fn auto(&self) -> bool {
        self.roi.is_none() && self.locates
    }

    /// Takes a read of `crop()` of a `width` x `height` video, made at `epoch`
    ///
    /// # Errors
    ///
    /// If the game's start FEN can't be read or isn't a legal position, which it always is
    pub fn on_read(
        &mut self,
        epoch: u64,
        detection: &Detection,
        width: f64,
        height: f64,
    ) -> Result<Step, PositionError> {
        // While looking for the board, a rough fit of the whole frame proposes a crop to read the frame again in, whose
        // fit decides (see AutoCrop::propose)
        if epoch == self.epoch
            && self.auto()
            && let Some(proposed) = self.auto_crop.propose(detection.fit.as_ref(), width, height)
        {
            return Ok(Step::ReadAgain(proposed));
        }
        self.take(epoch, detection, width, height)
    }

    /// Takes the read `Step::ReadAgain` asked for, in place of the first read
    ///
    /// # Errors
    ///
    /// If the game's start FEN can't be read or isn't a legal position, which it always is
    pub fn on_reread(
        &mut self,
        epoch: u64,
        detection: &Detection,
        width: f64,
        height: f64,
    ) -> Result<Step, PositionError> {
        self.take(epoch, detection, width, height)
    }

    fn take(&mut self, epoch: u64, detection: &Detection, width: f64, height: f64) -> Result<Step, PositionError> {
        // The board was looked for afresh while the frame was read (e.g. a new video started), so the frame is of the
        // old one
        if epoch != self.epoch {
            return Ok(Step::Ignored);
        }
        let auto = self.auto();
        if !detection.update.iter().all(|p| p.is_finite()) {
            return Ok(Step::NonFinite);
        }
        if !self.playing {
            return Ok(Step::Ignored);
        }
        let mut events = Vec::new();
        // Only reads of the board's crop with a good fit are used (see AutoCrop::update)
        let mut use_read = true;
        if auto {
            use_read = self.auto_crop.update(detection.fit.as_ref(), width, height, self.play_clock);
            if self.auto_crop.roi != self.auto_roi {
                self.auto_roi = self.auto_crop.roi;
                events.push(Event::Roi(self.auto_roi));
            }
        }
        // The board's own corners give its direction more surely than where the model looked. With a model that finds
        // the board, a frame without a good fit has no direction: where the model looked is noise when no board is in
        // view.
        let new_direction = if self.locates {
            detection.fit.as_ref().filter(|fit| good_fit(Some(fit))).map(|fit| board_direction(&fit.corners))
        } else {
            detection.direction
        };
        if let Some(new) = new_direction.filter(|d| d.iter().all(|v| v.is_finite())) {
            // Smoothed, so a board near 45 degrees does not flicker between orientations. The first frame starts it,
            // so it does not wait to climb from zero.
            let direction =
                self.direction.map_or(new, |old| [0.5 * old[0] + 0.5 * new[0], 0.5 * old[1] + 0.5 * new[1]]);
            self.direction = Some(direction);
            let orientation = get_orientation(direction);
            if self.orientation != Some(orientation) {
                self.orientation = Some(orientation);
                events.push(Event::Orientation(orientation));
            }
        }
        if !use_read {
            return Ok(Step::Read(events));
        }
        let elapsed = self.timed.then_some(self.play_clock - self.record_start);
        let tracked = TrackedGame { start: &self.game.start, moves: &self.game.moves };
        if let Some(shown) = self.tracker.update(&detection.update, self.play_clock, tracked)? {
            // A corrected move is timed from when it was played, which may be a few seconds back
            let ago: Vec<f64> = shown.times.iter().map(|t| t.map_or(f64::NAN, |t| self.play_clock - t)).collect();
            let moves = shown.board.moves();
            let times = update_times(&self.game.start, &self.game.moves, &self.game.times, &moves, elapsed, &ago)?;
            self.game = Game::from_board(&shown.board, false, times);
            events.push(Event::Update(self.game.clone()));
        }
        Ok(Step::Read(events))
    }

    /// Looks for the board afresh, e.g. in a new video, whose board may be elsewhere and turned another way
    pub fn reset_crop(&mut self) -> Vec<Event> {
        self.epoch += 1;
        self.auto_crop.reset();
        // Reported again from the next frame, even if it is the same
        self.direction = None;
        self.orientation = None;
        if self.auto_roi.take().is_some() { vec![Event::Roi(None)] } else { Vec::new() }
    }

    /// The board's region, or None to have the session find the board itself
    pub fn set_roi(&mut self, roi: Option<Roi>) -> Vec<Event> {
        self.roi = roi;
        // Looks for the board afresh if the region is cleared later
        self.reset_crop()
    }

    /// The side the user plays in play mode, or None to read whichever side is to move
    pub fn set_color(&mut self, color: Option<Color>) {
        self.color = color;
        if let Tracker::Play(tracker) = &mut self.tracker {
            tracker.set_color(color);
        }
    }

    /// Changes the game other than by the board; the tracker starts again from it, with its moves taken as final.
    /// Whether the game changed.
    ///
    /// # Errors
    ///
    /// If the new start FEN can't be read or isn't a legal position
    pub fn set_game(&mut self, change: GameChange) -> Result<bool, PositionError> {
        let start = change.start.unwrap_or_else(|| self.game.start.clone());
        if start == self.game.start
            && change.moves == self.game.moves
            && change.from_opponent == self.game.from_opponent
        {
            return Ok(false);
        }
        let board = make_board(&change.moves, &start)?;
        let times = if !self.timed {
            Vec::new()
        } else if let Some(times) = change.times {
            times
        } else if start == self.game.start {
            // By default, the times of the moves the game still has
            kept_times(&self.game.start, &self.game.moves, &self.game.times, &board.moves())?
        } else {
            Vec::new()
        };
        self.game = Game::from_board(&board, change.from_opponent, times);
        Ok(true)
    }

    /// Starts a new game, and the tracker afresh, even if the game had no moves
    ///
    /// # Errors
    ///
    /// If the new start FEN can't be read or isn't a legal position
    pub fn reset(&mut self, start: Option<&str>) -> Result<(), PositionError> {
        let start = start.unwrap_or(&self.game.start).to_string();
        make_board("", &start)?;
        self.game = Game::new(&start);
        self.tracker = make_tracker(self.play, self.color);
        Ok(())
    }

    /// The game so far as PGN, with any extra headers (e.g. White, Black, Event)
    ///
    /// # Errors
    ///
    /// If the game's start FEN can't be read or isn't a legal position, which it always is
    pub fn pgn(&self, headers: &[(String, String)]) -> Result<String, PositionError> {
        make_pgn(&self.game.start, &self.game.moves, &self.game.times, headers)
    }
}

fn make_tracker(play: bool, color: Option<Color>) -> Tracker {
    if play {
        let options = PlayOptions { color, tau: DEFAULT_TAU, hold: DEFAULT_HOLD };
        Tracker::Play(Box::new(PlayTracker::new(PlayWeights::default_weights(), options)))
    } else {
        Tracker::Beam(Box::new(BeamTracker::new(DEFAULT_BAYESIAN_OPTIONS, DEFAULT_BEAM_OPTIONS)))
    }
}
