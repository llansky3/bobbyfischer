# BobbyFisherModel: structure and what the AI "sees"

Source: [tinymodel.py](tinymodel.py) (class `BobbyFisherModel`, the class name is spelled "Fisher" in the code).
Tokenizer: [tinytokenizer.py](tinytokenizer.py) (`ChessTokenizer`).

---

## TL;DR

| Question | Answer |
|---|---|
| Does the neural network see the current board? | **NO.** There is no board, no pieces and no squares anywhere in the network. |
| Does the neural network know the chess rules? | **NO.** It never learns them. |
| Then why doesn't it play illegal moves? | The rules are **handed to it from outside** as a per-position `bias` vector (a legal-move mask built with `python-chess`). The network itself stays ignorant. |
| What does it see? | Only the **last 10 moves as text tokens** (e.g. `e4`, `Nf3`, `Bxc6`) and where each one sits in that window. |

---

## 1. What the model is

A minimal, hand-written transformer:

- 1 block, 1 attention head
- Embedding size 32
- Context window (`block_size`) of 10 moves
- Plain tensors and manual SGD, no `nn.Module`

Pipeline of `forward()`:

```
last 10 move tokens (B, 10)
   │
   ▼
token embedding C[idx]  +  position embedding P          → x      (B, 10, 32)
   │
   ▼
self-attention (Wq, Wk, Wv), residual                    → x      (B, 10, 32)
   │
   ▼
feed-forward (Wf1 → ReLU → Wf2), residual                → x      (B, 10, 32)
   │
   ▼
take ONLY the last position  x[:, -1, :]
   │
   ▼
Wout, bout  → logits over the whole move vocabulary      (B, V)
   │
   ▼
+ bias (from OUTSIDE: legality mask [+ material prior])  → final scores
   │
   ▼
softmax / cross-entropy against the move Fischer really played
```

`V` = vocabulary size = `tokenizer.n_encoding_tokens`: every distinct SAN move string found in the PGN data, plus `<unk>` (id 0).

---

## 2. The embedding: what a "token" actually is

The tokenizer ([tinytokenizer.py](tinytokenizer.py)) splits the PGN text on whitespace. **Each whole move string is one token**:

```
"e4 e5 Nf3 Nc6 Bb5 a6"  →  [id(e4), id(e5), id(Nf3), id(Nc6), id(Bb5), id(a6)]
```

Key consequences:

- `Nf3` is **one opaque ID**, like a word in a dictionary. The model does not know that it means "a knight goes to f3". It has no concept of knight, f3 or squares.
- `Nf3` (White) and `Nf3` (Black) are the **same token**. Nothing in the embedding says which side moved.
- `Bxc6` and `Bxc6+` are **different, unrelated tokens**. Annotations (`+`, `#`, `!`, `?`) can split what is really one move.
- A move never seen during tokenizer building maps to `<unk>` (0).

Two embedding tables are summed (`x = C[idx] + P`):

| Table | Shape | Meaning |
|---|---|---|
| `C` | `(V, 32)` | "Which move is this?" Each move ID gets a learned 32-number vector. |
| `P` | `(10, 32)` | "Which slot in the window?" Slot 0 is the oldest move, slot 9 is the most recent. |

Notes:

- The vectors start as small random numbers (`init_tensor` uses `randn * 0.1`) and only gain meaning through training. Moves that tend to appear in similar situations end up with similar vectors. This is similarity of *usage*, not of *chess meaning*.
- Before the game has 10 moves, the window is padded with the `.` token (see the dataset preparation in `bobbyfischer-4.py`: `context = [move_to_int['.']] * block_size`).

---

## 3. The model structure, component by component

### Self-attention (`Wq`, `Wk`, `Wv`)
Each of the 10 positions asks "which of the other 10 moves matter for me?" via a 10×10 attention matrix (`softmax(q·kᵀ / √32)`), then mixes in a weighted sum of the values. This lets the model pick up patterns like "the move 2 plies ago was `Nf3`" or "an opening sequence is under way".

- **No causal mask.** All 10 positions can see each other. This is fine because everything in the window is already in the past.
- Single head, so one attention pattern per position.

### Feed-forward (`Wf1`, `Wf2`)
Per position: expand 32 → 128, ReLU, shrink 128 → 32, with a residual connection. This is the "thinking" step on whatever attention gathered.

### Output (`Wout`, `bout`)
Only the vector at the **last position** is used. It is projected to `V` scores, one per possible move. `bout` adds a learned per-move popularity (how often Fischer plays that move in general).

### No normalisation, no dropout
No LayerNorm and no dropout. It is a deliberately tiny, educational model.

### Parameter count
`65·V + 11,744` in total:

- `C`, `Wout`: 32·V each
- `bout`: V
- Everything else is a fixed 11,744 (`P` 320, `Wq/Wk/Wv` 3,072, `Wf1` 4,096, `bf1` 128, `Wf2` 4,096, `bf2` 32)

---

## 4. What the AI "sees" when predicting the next move

Concretely, one input to the network is **ten integers**, for example:

```
[ '.', '.', 'e4', 'e5', 'Nf3', 'Nc6', 'Bb5', 'a6', 'Ba4', 'Nf6' ]
        ↓ tokenizer
[  3 ,  3 ,  17 ,  21 ,   42 ,   58 ,   63 ,  12 ,   77 ,   90 ]
```

That is all. From this it outputs a score for every move in the vocabulary.

### ❌ It does NOT see the current board

- There is **no board tensor** (no 8×8 grid, no piece planes, no FEN).
- The model never "knows" where any piece stands. It can only *guess* at the position from the move history, and it does so poorly:
  - Anything older than **10 moves** is **completely forgotten**. In the middle game it is blind to most of what has happened.
  - It cannot track captures, castling, promotions or which pieces are still alive. `Bxc6` is just an ID, with no "a bishop took a knight, so one piece is gone".
  - It cannot tell whose turn it is except through patterns in the sequence (and the padding `.` tokens at the start).
- It is essentially a **move-sequence autocomplete**: "after these 10 moves, which move did Fischer usually play next?"

### ❌ It does NOT know the chess rules

- The network contains **no representation of how pieces move**, no check, no pins, no castling rights and no en passant.
- Nothing in `C`, `P`, attention or the feed-forward layers encodes legality.
- Left to itself, it would happily give high scores to illegal moves (a knight jumping onto its own piece, a move into check, a piece that is not on the board).

### ⚠️ But: the rules are injected from outside

This is the subtle part. `forward(idx, bias)` takes a **second input**, `bias`, with one number per vocabulary move:

```python
legal = bias > self.ILLEGAL / 2
return logits + torch.where(legal, self.material_w * bias, bias)
```

- During dataset preparation, a real chess engine library (`python-chess`) replays the game **board by board** and computes, for each position, which moves are legal (see `legal_mask` / `move_bias` in `bobbyfischer-4.py`).
- Illegal moves get `-1e9`, which becomes practically 0 probability after softmax.
- So **the board and the rules do exist, but outside the neural network**. They act as a filter on the model's output. The model only chooses *among the legal moves* and never learns *why* they are legal.

Think of it as: **a blindfolded player who only remembers the last 10 moves, with a referee who whispers the list of legal moves before each turn.** The referee knows the board and the rules, and the player knows neither.

Same story for the optional **material prior** (`move_bias` computes a capture/recapture score, `material_w` scales it): it is also computed from the real board outside the network and added to the logits.

---

## 5. Things worth knowing / possible gotchas

1. **`material_w` is not trained.** `self.material_w` is commented out of `self.parameters` (line 101) and never gets `requires_grad`, so it stays at its initial value `0.1`. The final `print` still says "learned material_w=…", which is misleading.
2. **`bias` is expected to be a float tensor.** `forward` compares it against `ILLEGAL / 2` and multiplies it by `material_w`. In `bobbyfischer-4.py` as I read it, `move_bias(board)` (float, with material) is commented out in favour of `legal_mask(board)`, which returns a **boolean** mask. A bool tensor does not produce `-1e9` for illegal moves, so the legal-move filtering would not work as the `forward` docstring describes. Worth checking against what you actually run.
3. **Moves not in the training vocabulary can never be predicted.** The output layer only covers known SAN strings, and unknown ones become `<unk>`.
4. **Same token for both colours.** The model has no side-to-move input at all.
5. **Training:** plain SGD with a hand-written loop, 100,000 steps, batch 64, learning rate 0.1 and then 0.01 after step 70,000. The loss is cross-entropy against the move Fischer actually played, so the model imitates his move *frequencies* given the recent history. It does not evaluate positions or search.

---

## 5b. What would change if `material_w` were trained

To train it, uncomment `self.material_w` in `self.parameters` (line 101). The `train()` loop then sets `requires_grad = True` on it and updates it with the same SGD step as every other weight. Nothing else in the code needs to change.

### Mechanics

The final scores are `logits + material_w * bias` for legal moves. The gradient of the loss with respect to `material_w` is, summed over the batch:

```
dL/dw = Σ_batch Σ_legal moves j  ( p_j − y_j ) · bias_j
```

(`p_j` is the predicted probability and `y_j` is 1 for the move Fischer played, else 0.) In words: `material_w` goes **up** if the move Fischer actually played tends to have a higher material score than the model's current expectation. It goes **down** if he tends to play moves that are worse materially than the model expects.

Illegal moves go through the `torch.where` branch that uses `bias` directly (the `-1e9`), so they contribute **no gradient** to `material_w`. This is why the `torch.where` is needed, since otherwise `-1e9 · w` would blow up.

### What you get

| | `material_w` fixed at 0.1 (now) | `material_w` trained |
|---|---|---|
| Parameter count | `65·V + 11,744` | `65·V + 11,745` (+1 scalar) |
| Strength of the material prior | Arbitrary, picked by hand | Fitted to Fischer's actual games |
| Final `print` ("learned material_w=…") | Misleading, it prints the initial 0.1 | Truthful |
| Interpretability | None | One number describing Fischer's "material appetite" |

How to read the learned value:

- **Near 0:** in this data, Fischer's moves are not explained by the capture/recapture heuristic. The prior adds nothing.
- **Clearly positive** (e.g. 0.5 to 2): he tends to pick moves that win or keep material. The model is pushed toward captures and away from hanging pieces.
- **Negative:** the data contradicts the prior. Possible causes are real sacrifices, or the short capture-only look-ahead in `material_score` being a noisy measure.

### Why it matters more than it looks

The network cannot see the board, so it has **no other way to know about material**. `material_w` is the only dial that lets material information from `python-chess` influence the prediction. Training it lets the model decide how much to listen to that information.

### Caveats

1. **It only works with a float material `bias`.** With `move_bias` (legal moves get their material score, illegal get `-1e9`) it learns something. With a plain legal mask where legal moves have bias 0 (or a bool mask), `material_w * bias = 0` for every legal move. The gradient is then exactly 0 and `material_w` never moves, so training it changes nothing. This ties in with gotcha 2 above.
2. **Update scale.** `material_w` is a single weight that is touched by every example, and `bias` values are in pawns (they can reach ±9 or more). With `lr = 0.1` its gradient can be much larger than that of an average weight, so it may oscillate early on. The drop to `lr = 0.01` after step 70,000 helps late in training. If the loss gets noisy, give it a smaller learning rate or normalise/clip the bias.
3. **Keep it at inference time.** The learned value is part of the model. Whatever generates moves must use the trained `material_w` and not re-create it at 0.1.

---

## 6. Mental model summary

| | Neural network | Outside helper (`python-chess`) |
|---|---|---|
| Knows the board | ❌ | ✅ |
| Knows the rules / legal moves | ❌ | ✅ (passed in as `bias`) |
| Knows material balance | ❌ | ✅ (optional `move_bias`) |
| Sees the last 10 moves as tokens | ✅ | n/a |
| Learns Fischer's style / habits | ✅ (only through move-history patterns) | ❌ |
