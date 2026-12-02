

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt # for making figures

# https://github.com/karpathy/nn-zero-to-hero/tree/master/lectures/makemore

# https://www.pgnmentor.com/files.html

import re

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
move_to_int = {"<unk>": 0}
int_to_move = {0: "<unk>"}
next_id = 1
for pgn_moves in pgn_data:
    for move in pgn_moves.split():
        if move not in move_to_int:
            move_to_int[move] = next_id
            int_to_move[next_id] = move
            next_id += 1
n_encoding_tokens = len(move_to_int)
print(f'Vocabulary with size={n_encoding_tokens} created!')

# print(f"Move to Int Mapping: {move_to_int}")
# print(f"Int to Move Mapping: {int_to_move}")

def encode(pgn_moves):
    """Converts move string to its integer token."""
    # .get() returns the value for 'move_str', or the <unk> token (0) if not found.
    return [move_to_int.get(move, 0) for move in pgn_moves.split()]

def decode(pgn_tokens):
    """Converts an integer tokens back to its move string."""
    # .get() returns the move for 'token', or the <unk> string if not found.
    return [int_to_move.get(token, "<unk>") for token in pgn_tokens] 

tokenized_pgn_data = [encode(x) for x in pgn_data]

# print(tokenized_pgn_data)
# print(decode(tokenized_pgn_data[0]))

# --- Building training dataset
block_size = 10 # context length: how many moves do we take to predict the next one?
X, Y = [], []
for pgn_tokens in tokenized_pgn_data:
    context = [move_to_int['.']] * block_size
    for t in pgn_tokens[1:]:
        X.append(context)
        Y.append(t)
        context = context[1:] + [t] # crop and append

# --- 1. Set Up Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

X = torch.tensor(X).to(device) # inputs
Y = torch.tensor(Y).to(device) # labels
print(f'X and Y shapes: {X.shape}, {Y.shape}')

# --- Neural net ---
#
# A minimal transformer: one block, one attention head.
#   token embedding + position embedding
#   -> self-attention (+ residual connection)
#   -> feed-forward network (+ residual connection)
#   -> take the vector of the LAST position -> logits for the next move
#
n_embedding = 32            # size of the vector representing each move
n_ff = 4 * n_embedding      # hidden size of the feed-forward network

g = torch.Generator(device=device).manual_seed(11423223447) # for reproducibility

def init(*shape):
    # small random numbers keep the first training steps stable
    return (torch.randn(shape, generator=g, device=device) * 0.1)

C   = init(n_encoding_tokens, n_embedding)  # token embedding: which move is it?
P   = init(block_size, n_embedding)         # position embedding: where in the context is it?

Wq  = init(n_embedding, n_embedding)        # attention: query ("what am I looking for?")
Wk  = init(n_embedding, n_embedding)        # attention: key   ("what do I contain?")
Wv  = init(n_embedding, n_embedding)        # attention: value ("what do I pass on?")

Wf1 = init(n_embedding, n_ff)               # feed-forward: expand
bf1 = torch.zeros(n_ff, device=device)
Wf2 = init(n_ff, n_embedding)               # feed-forward: shrink back
bf2 = torch.zeros(n_embedding, device=device)

Wout = init(n_embedding, n_encoding_tokens) # final layer: vector -> score per possible move
bout = torch.zeros(n_encoding_tokens, device=device)

parameters = [C, P, Wq, Wk, Wv, Wf1, bf1, Wf2, bf2, Wout, bout]

def forward(idx):
    """idx: (B, block_size) token ids -> logits (B, n_encoding_tokens)"""
    # 1. Embed tokens and add their position
    x = C[idx] + P                                   # (B, T, E)

    # 2. Self-attention: every move looks at all moves in the context
    q = x @ Wq                                       # (B, T, E)
    k = x @ Wk                                       # (B, T, E)
    v = x @ Wv                                       # (B, T, E)
    scores = q @ k.transpose(1, 2) / n_embedding**0.5  # (B, T, T) how much does i care about j
    weights = F.softmax(scores, dim=-1)              # each row sums to 1
    x = x + weights @ v                              # residual: add the attended info (B, T, E)
    # (No causal mask needed: the whole context is already the past,
    #  and we only use the last position's output below.)

    # 3. Feed-forward network: think about what was gathered, per position
    x = x + torch.relu(x @ Wf1 + bf1) @ Wf2 + bf2    # residual (B, T, E)

    # 4. Predict the next move from the last position
    return x[:, -1, :] @ Wout + bout                 # (B, n_encoding_tokens)

print(f'Number of parameters = {sum(p.nelement() for p in parameters)}')

for p in parameters:
    p.requires_grad = True

lossi = []
stepi = []

print('[', end='')
n_batch = 64
for i in range(100000):
    # minibatch construct
    ix = torch.randint(0, X.shape[0], (n_batch,), device=device)
    
    # forward pass
    logits = forward(X[ix]) # (n_batch, n_encoding_tokens)
    loss = F.cross_entropy(logits, Y[ix])
    # print(f'Loss={loss.item()}')
    
    # backward pass
    for p in parameters:
        p.grad = None
    loss.backward()
    
    # update
    #lr = lrs[i]
    lr = 0.1 if i < 100000 else 0.01
    for p in parameters:
        p.data += -lr * p.grad

    # track stats
    stepi.append(i)
    lossi.append(loss.item())
    if i % 1000 == 0:
        print('.', end='', flush=True)
print(f'] Final Loss={loss.item()}')

# plt.plot(stepi, lossi)
# plt.title("Optimization cycle")
# plt.xlabel("Iteration")
# plt.ylabel("Loss")
# plt.show() 


# --- Sample from the model by playing chess ---
import chess
import chess.svg
import random
board = chess.Board()

g = torch.Generator(device=device).manual_seed(2147483647 + 10)
out = []
context = [move_to_int['.']] * block_size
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
    
    ix = move_to_int[move]
    context = context[1:] + [ix]
    out.append(ix)
    board.push_san(move)
    
    # --- Black: AI turn
    legal_moves = [board.san(x) for x in list(board.legal_moves)]
    with torch.no_grad():
        logits = forward(torch.tensor([context], device=device))
    probs = F.softmax(logits, dim=1)
    attempts = 0
    while True:
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        move = int_to_move[ix]
        if move in legal_moves:
            break # Legal move found - exit the loop
        else:
            print(f'Illegal move generated: {move}! Trying again!')
            attempts += 1
            if attempts >= 10:
                # Not achieving a legal move - make a random one
                print('Random move!')
                move = random.choice(legal_moves)
                ix = move_to_int[move]
                break
    context = context[1:] + [ix]
    out.append(ix)
    board.push_san(move)
    if not keepPlaying or board.is_game_over(): 
        break    
       
moves = decode(out)
print(moves)

print('--- done ---')
