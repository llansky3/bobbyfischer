

import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("QtAgg")  # interactive backend (PyQt6 from requirements.txt)
import matplotlib.pyplot as plt # for making figures

# https://github.com/karpathy/nn-zero-to-hero/tree/master/lectures/makemore

# https://www.pgnmentor.com/files.html

import pickle
import re
import hashlib
from pathlib import Path

with open(__file__, "rb") as f:
    file_hash = hashlib.file_digest(f, "sha256").hexdigest()
    file_data = Path(f'data/{file_hash}.pkl')

# Dataset preparation
def truncate_at_result(pgn_string, results_dict):
    """
    Removes all characters from a string after and including the first
    occurrence of any key from the results_dict.
    """
    # Find the indices of all possible game results
    indices = [pgn_string.find(result) for result in results_dict.keys()]

    # Filter out the -1s (for results that were not found)
    found_indices = [i for i in indices if i != -1]

    # If any results were found, truncate the string at the earliest one
    if found_indices:
        earliest = min(found_indices)
        return pgn_string[:earliest].strip()
    
    # Otherwise, return the original string
    return pgn_string

game_results = {
    '1-0':      'White wins',
    '1/2-1/2':  'Draw',
    '0-1':      'Black wins'
}

pgn_data = open('pgn/Fischer.pgn', 'r').read()
pgn_data = pgn_data.split("\n1.")
pgn_data = pgn_data[1:]
pgn_data = [x.replace('\n', ' ').strip() for x in pgn_data]
pgn_data = [f'1.{x}' for x in pgn_data]
pgn_data = [truncate_at_result(x, game_results) for x in pgn_data]
pgn_data = [re.sub(r'\d+\.\s*', '', x) for x in pgn_data]
pgn_data = [f'. {x} .' for x in pgn_data]
# pgn_data = [x.find("1.") for x in pgn_data]

# Just 10 games
n_games = len(pgn_data) # 500
pgn_data = pgn_data[:n_games]

# Print the final list
print(f'Loaded {len(pgn_data)} games!')

# --- Tokenizer ---
from tinytokenizer import ChessTokenizer

chess_tokenizer = ChessTokenizer(pgn_data)
tokenized_pgn_data = [chess_tokenizer.encode(x) for x in pgn_data]

# print(tokenized_pgn_data)
# print(decode(tokenized_pgn_data[0]))

# --- Building training dataset
import chess
import chess.svg
import random

block_size = 10 # context length: how many moves do we take to predict the next one?

ILLEGAL = -1e9          # bias for illegal moves: practically zero probability
material_weight_init = 0.1   # starting logit bonus/penalty per pawn of material won/lost (learned during training)

PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
               chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

def capture_value(board, mv):
    """Material gained by playing mv (captured piece + promotion bonus)."""
    if board.is_en_passant(mv):
        v = 1
    else:
        captured = board.piece_at(mv.to_square)
        v = PIECE_VALUE[captured.piece_type] if captured else 0
    if mv.promotion:
        v += PIECE_VALUE[mv.promotion] - 1
    return v

def best_capture(board):
    """Most material the side to move can win with a single capture (0 if none)."""
    best = 0
    for mv in board.legal_moves:
        if board.is_capture(mv) or mv.promotion:
            best = max(best, capture_value(board, mv))
    return best

def material_score(board, mv):
    """Material outcome of mv, in pawns, from the mover's point of view:
    what I win now, minus the worst the opponent can do to me with a capture,
    after I recapture the best I can (a short capture-only look-ahead)."""
    gain = capture_value(board, mv)
    board.push(mv)
    worst_loss = 0
    for reply in list(board.legal_moves):
        if not (board.is_capture(reply) or reply.promotion):
            continue
        loss = capture_value(board, reply)
        board.push(reply)
        loss -= best_capture(board)   # my recapture
        board.pop()
        worst_loss = max(worst_loss, loss)
    board.pop()
    return gain - worst_loss

def move_bias(board):
    """Vector over the vocabulary added to the model's logits:
       - illegal moves:  -1e9   (the rules of chess)
       - legal moves:    raw material_score in pawns (win material = positive, lose it = negative);
                         scaled by the learnable material_w inside forward()
    """
    bias = torch.full((chess_tokenizer.n_encoding_tokens,), ILLEGAL)
    for mv in list(board.legal_moves):
        ix = chess_tokenizer.move_to_int.get(board.san(mv), 0)
        if ix != 0:
            bias[ix] = material_score(board, mv)
    return bias

def legal_mask(board):
    """Boolean vector over the vocabulary: True for every move that is legal on this board.
    This is how the rules of chess are given to the model (instead of making it
    guess them from the games)."""
    mask = torch.zeros(chess_tokenizer.n_encoding_tokens, dtype=torch.bool)
    for mv in board.legal_moves:
        ix = chess_tokenizer.move_to_int.get(board.san(mv), 0)
        if ix != 0:
            mask[ix] = True
    return mask

if file_data.is_file():
    # Just load the data if things have not changed 
    with file_data.open('rb') as f:
        X, Y, M = pickle.load(f)
        print(f'Dataset loaded from {file_data}!')
else:
    X, Y, M = [], [], []
    n_unparsable = 0
    k = 0
    print('Preparing dataset: [', end='')
    for pgn_tokens in tokenized_pgn_data:
        board = chess.Board()
        context = [chess_tokenizer.move_to_int['.']] * block_size
        for t in pgn_tokens[1:-1]:  # skip the leading and trailing '.' markers
            # mask = move_bias(board)
            mask = legal_mask(board)
            if mask[t] <= ILLEGAL / 2:
                # The game text doesn't match the rules (odd notation / annotation): drop the rest of the game
                n_unparsable += 1
                break
            X.append(context)
            Y.append(t)
            M.append(mask)
            board.push_san(chess_tokenizer.int_to_move[t])
            context = context[1:] + [t] # crop and append
            if k % 1000 == 0:
                print('.', end='', flush=True)
            k += 1
    print(']')
    print(f'Games cut short because of unparsable moves: {n_unparsable}')

    # Save the data
    with file_data.open('wb') as f:
        pickle.dump((X, Y, M), f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f'Dataset saved to {file_data}!')

# --- Model ---
from tinymodel import BobbyFisherModel

bobby_fischer_model = BobbyFisherModel(X, Y, M, chess_tokenizer)
bobby_fischer_model.train()

# --- Sample from the model by playing chess ---
board = chess.Board()

g =torch.Generator(device=bobby_fischer_model.device).manual_seed(2147483647 + 10)
out = []
context = [chess_tokenizer.move_to_int['.']] * block_size
keepPlaying = True
while keepPlaying:
    # Show it on the board
    board_svg =chess.svg.board(board)
    with open("board.svg", "w") as f:
        f.write(board_svg)
    
    # --- White: Human turn
    legal_moves = [board.san(x) for x in list(board.legal_moves)]
    while True:
        move = input("Enter your move in SAN: ")
        if move.lower() == 'exit':
            keepPlaying = False    
            break
        if move in legal_moves:
            break
        else:
            print(f'Illegal move {move} - please try again')

    if not keepPlaying or board.is_game_over(): 
        break
    
    ix = chess_tokenizer.move_to_int.get(move, 0)
    context = context[1:] + [ix]
    out.append(ix)
    board.push_san(move)
    if board.is_game_over():
        break

    # --- Black: AI turn
    bias = move_bias(board).to(bobby_fischer_model.device)
    if (bias > bobby_fischer_model.ILLEGAL / 2).any():
        with torch.no_grad():
            logits = bobby_fischer_model.forward(torch.tensor([context], device=bobby_fischer_model.device), bias[None, :])
        probs = F.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        move = chess_tokenizer.int_to_move[ix]
    else:
        # All legal moves are unknown to the vocabulary: play a random legal move
        print('Random move by AI!')
        move = board.san(random.choice(list(board.legal_moves)))
        ix = chess_tokenizer.move_to_int.get(move, 0)
    context = context[1:] + [ix]
    out.append(ix)
    board.push_san(move)
    if not keepPlaying or board.is_game_over(): 
        break    
       
moves = chess_tokenizer.decode(out)
print(moves)

print('--- done ---')
