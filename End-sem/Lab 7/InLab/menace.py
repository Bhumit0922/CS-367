import random
import json
from collections import defaultdict, deque

INITIAL_BEADS = 3
REWARD_WIN = 3
REWARD_DRAW = 1
PUNISH_LOSS = 1

BOARD_LEN = 9


def empty_board():
    return tuple([" "] * BOARD_LEN)


def board_to_key(board):
    """Use tuple of chars as a dict key for a state."""
    return tuple(board)


def legal_moves(board):
    return [i for i, v in enumerate(board) if v == " "]


def apply_move(board, idx, mark):
    b = list(board)
    b[idx] = mark
    return tuple(b)


def check_winner(board):
    lines = [
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
        (0, 4, 8),
        (2, 4, 6),
    ]
    for a, b, c in lines:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    if " " not in board:
        return "D"  # draw
    return None


class MENACE:
    def __init__(self, initial_beads=INITIAL_BEADS):
        self.boxes = {}
        self.initial_beads = initial_beads

    def ensure_box(self, state_key):
        if state_key in self.boxes:
            return
        counts = [0] * BOARD_LEN
        legal = legal_moves(state_key)
        for i in legal:
            counts[i] = self.initial_beads
        self.boxes[state_key] = counts

    def choose_move(self, board):
        state_key = board_to_key(board)
        self.ensure_box(state_key)
        counts = self.boxes[state_key]
        total = sum(counts)
        if total <= 0:
            legal = legal_moves(board)
            for i in legal:
                counts[i] = max(1, self.initial_beads)
            total = sum(counts)
            self.boxes[state_key] = counts

        choices = []
        for idx, c in enumerate(counts):
            if c > 0:
                choices.extend([idx] * c)
        move = random.choice(choices)
        return move, state_key

    def reinforce(self, history, result):
        if result == "X":
            delta = REWARD_WIN
        elif result == "D":
            delta = REWARD_DRAW
        else:
            delta = -PUNISH_LOSS

        for state_key, move in history:
            counts = self.boxes[state_key]
            if delta > 0:
                counts[move] += delta
            else:
                counts[move] = max(0, counts[move] + delta)
            self.boxes[state_key] = counts

    def save(self, filename):
        with open(filename, "w") as f:
            json.dump(self.boxes, f)

    def load(self, filename):
        with open(filename, "r") as f:
            self.boxes = json.load(f)

            self.boxes = {tuple(eval(k)): v for k, v in self.boxes.items()}


def random_player(board):
    return random.choice(legal_moves(board))


def greedy_player(board, my_mark="O"):
    for m in legal_moves(board):
        nb = apply_move(board, m, my_mark)
        if check_winner(nb) == my_mark:
            return m
    return random_player(board)


def play_game(menace, opponent_func, train=True, verbose=False):
    board = empty_board()
    history = []
    current = "X"
    while True:
        if current == "X":
            move, state_key = menace.choose_move(board)
            history.append((state_key, move))
            board = apply_move(board, move, "X")
        else:
            move = opponent_func(board)
            board = apply_move(board, move, "O")

        if verbose:
            print_board(board)

        winner = check_winner(board)
        if winner is not None:
            if train:
                menace.reinforce(history, winner)
            return winner, history

        current = "O" if current == "X" else "X"


def print_board(board):
    s = ""
    for i in range(9):
        s += board[i] if board[i] != " " else "."
        if i % 3 == 2:
            s += "\n"


def train_menace(iterations=5000, opponent=random_player):
    m = MENACE()
    stats = {"X": 0, "O": 0, "D": 0}
    for i in range(iterations):
        result, _ = play_game(m, opponent, train=True)
        stats[result] += 1
        if (i + 1) % (iterations // 5) == 0:
            print(
                f"After {i+1} games: X(win)={stats['X']} O(win)={stats['O']} Draws={stats['D']}"
            )
    return m, stats


if __name__ == "__main__":
    print("Training MENACE vs random player (X is MENACE)...")
    menace_engine, stats = train_menace(2000, opponent=random_player)
    print("Training done. Final stats:", stats)

    print("\nDemonstration game vs greedy opponent (no training):")
    res, hist = play_game(
        menace_engine,
        opponent_func=lambda b: greedy_player(b, "O"),
        train=False,
        verbose=True,
    )
    print("Result:", res)
