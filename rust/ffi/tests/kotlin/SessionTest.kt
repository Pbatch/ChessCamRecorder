// Drives a Session through the Kotlin bindings as an Android recorder would, on the JVM against the host library.
// Run by scripts/test-ffi-kotlin.sh.
import net.chesscam.core.*
import kotlin.concurrent.thread

const val SURE = 0.999
const val LABELS = "bknpqrBKNPQR."

// A frame the model is sure of, in square order (a1..h8), 13 labels a square
fun oneHot(fen: String): List<Double> {
    val ranks = fen.split(" ")[0].split("/")
    val labels = IntArray(64) { 12 }
    ranks.forEachIndexed { i, rank ->
        var file = 0
        for (c in rank) {
            if (c.isDigit()) file += c.digitToInt() else { labels[8 * (7 - i) + file] = LABELS.indexOf(c); file += 1 }
        }
    }
    return (0 until 64 * 13).map { if (it % 13 == labels[it / 13]) SURE else (1 - SURE) / 12 }
}

fun check(ok: Boolean, what: String) { if (!ok) throw AssertionError(what) }

fun main() {
    val start = startFen()
    val afterE4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    val afterE4E5 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"

    val session = Session(SessionOptions(locates = false, roi = Roi(0.0, 0.0, 640.0, 640.0)))
    var clock = 0.0
    session.tick(clock, 1.0)
    session.start()
    val updates = mutableListOf<Game>()
    fun play(fen: String, seconds: Int) {
        repeat(seconds * 4) {
            clock += 250.0
            session.tick(clock, 1.0)
            val step = session.onRead(session.epoch(), Detection(oneHot(fen), null, null), 1280.0, 720.0)
            if (step is Step.Read) step.events.filterIsInstance<Event.Update>().forEach { updates += it.game }
        }
    }
    play(start, 2)
    play(afterE4, 3)
    play(afterE4E5, 3)
    val game = session.game()
    check(game.moves == "1. e4 e5", "moves: ${game.moves}")
    check(updates.last() == game, "last update is the game")
    check(game.times.size == 2, "times: ${game.times}")
    val pgn = session.pgn(listOf(Header("White", "Kotlin")))
    check(pgn.contains("[White \"Kotlin\"]") && pgn.contains("1. e4 { [%emt 0:00:02] } e5"), pgn)

    // The game kept by the app, and errors as exceptions
    val board = GameBoard.fromMoves(game.moves, start)
    check(board.playSan("Nf3") == "g1f3", "Nf3")
    check(board.history().map { it.san } == listOf("e4", "e5", "Nf3"), "history")
    check(board.legalMoves().size == 29, "legal moves: ${board.legalMoves().size}")
    try {
        GameBoard("not a fen")
        throw AssertionError("no error")
    } catch (e: ChessException.Fen) {
        check(e.fen == "not a fen", "fen error")
    }

    // From raw model outputs: probabilities in FEN order (a8..h1), 13 classes in the model's order
    val probs = FloatArray(64 * 13) { if (it % 13 == 0) 1f else 0f }.toList()
    val detection = detectionFromOutputs(probs, null, null, Roi(0.0, 0.0, 320.0, 320.0))
    check(detection.update.size == 832 && detection.fit == null, "detection")

    // Shared between threads, as a camera thread and the UI would
    val workers = (1..4).map { thread { repeat(200) { session.game(); session.epoch(); session.crop() } } }
    workers.forEach { it.join() }
    session.close()
    println("Kotlin bindings OK: ${game.moves}, times ${game.times}")
}
