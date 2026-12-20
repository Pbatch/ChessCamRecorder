import { parseFen } from "../rules/position.js";
import type { GameBoard } from "./board.js";

// The last one or two moves, numbered from the board's start position, e.g. "3...Nc6 4.Bb5"
export const getMoveText = (board: GameBoard): string => {
  const setup = parseFen(board.start);
  const initialPly = (setup.fullmoves - 1) * 2 + (setup.turn === "white" ? 0 : 1);
  const firstIndex = Math.max(0, board.history.length - 2);

  return board.history
    .slice(firstIndex)
    .map(({ san }, offset) => {
      const ply = initialPly + firstIndex + offset;
      const moveNumber = Math.floor(ply / 2) + 1;
      if (ply % 2 === 0) {
        return `${moveNumber}.${san}`;
      }
      return offset === 0 ? `${moveNumber}...${san}` : san;
    })
    .join(" ");
};
