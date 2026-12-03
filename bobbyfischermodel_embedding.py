from abc import ABC, abstractmethod

# Neural networks
import torch
import torch.nn.functional as F

# For making figures
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt # for making figures

from tinymodel import TinyModel

class BobbyFisherModel_Embedding(TinyModel):
    """Tiny model for Play chess like Bobby Fischer."""
    def __init__(self, X, Y, M, tokenizer):
        super().__init__('Bobby Fischer tiny model')
        self.X = torch.tensor(X).to(self.device) # inputs
        self.Y = torch.tensor(Y).to(self.device) # labels
        self.M = torch.stack(M).to(self.device)  # legal-move masks (N, n_encoding_tokens), bool
        self.tokenizer = tokenizer
        self.print_msg(f'X, Y and M shapes: {self.X.shape}, {self.Y.shape}, {self.M.shape}')
        self.print_msg(f'using {tokenizer}')

        # --- Neural net ---
        #
        # Embedding-only model: the embedding part of tinymodel.py, nothing else
        # (no self-attention, no feed-forward network, no trained output layer).
        #   token embedding + position embedding
        #   -> mean over the positions
        #   -> logits = x @ C.T  (tied weights: the output space IS the embedding space)
        #

        self.block_size = 10             # context length: how many moves do we take to predict the next one?
        self.n_embedding = 32            # size of the vector representing each move

        # Embedding look-ups
        self.C   = self.init_tensor(self.tokenizer.n_encoding_tokens, self.n_embedding)  # token embedding: which move is it?
        self.P   = self.init_tensor(self.block_size, self.n_embedding)         # position embedding: where in the context is it?

        self.parameters = [
            self.C,
            self.P,
        ]

        self.print_msg(f'number of parameters = {sum(p.nelement() for p in self.parameters)}')

        self.ILLEGAL = -1e9          # logit for illegal moves: practically zero probability

    def forward(self, idx, mask):
        """idx: (B, block_size) token ids, mask: (B, n_encoding_tokens) bool, True = legal move
        -> logits (B, n_encoding_tokens), with illegal moves ruled out"""
        # 1. Embed tokens and add their position (as in tinymodel.py)
        x = self.C[idx] + self.P                                # (B, T, E)

        # 2. Combine the positions: mean over the context (bag of moves)
        # Now arrow !
        x = x.mean(dim=1)                                       # (B, E)

        # 3. Read-out with tied weights: score of a move = how well x lines up with its embedding
        logits = x @ self.C.T                                   # (B, n_encoding_tokens)

        # 4. Apply the rules: illegal moves get (practically) zero probability.
        #    The network learns what is left: Fischer's preferences.
        return logits.masked_fill(~mask, self.ILLEGAL)


    def train(self):
        """Train the model."""

        for p in self.parameters:
            p.requires_grad = True

        lossi = []
        stepi = []

        print(f'{self.name}: training [', end='')
        n_batch = 64
        for i in range(100000):
            # minibatch construct
            ix = self.randint(0, self.X.shape[0], n_batch)
            
            # forward pass
            logits = self.forward(self.X[ix], self.M[ix]) # (n_batch, n_encoding_tokens)
            loss = F.cross_entropy(logits, self.Y[ix])
            # print(f'Loss={loss.item()}')
            
            # backward pass
            for p in self.parameters:
                p.grad = None
            loss.backward()
            
            # update
            #lr = lrs[i]
            lr = 0.1 if i < 70000 else 0.01
            for p in self.parameters:
                p.data += -lr * p.grad

            # track stats
            stepi.append(i)
            lossi.append(loss.item())
            if i % 1000 == 0:
                print('.', end='', flush=True)

        # Show and plot training results
        avg_loss = sum(lossi[-1000:]) / len(lossi[-1000:])
        print(f'] Final batch Loss={loss.item():.4f}  Avg of last 1000 batches={avg_loss:.4f}')

        import numpy as np
        window = 1000  # same window as the "Avg of last 1000 batches" printed above
        avg_lossi = np.convolve(lossi, np.ones(window) / window, mode='valid')  # moving average
        plt.plot(stepi, lossi, alpha=0.2, label="Batch loss")
        plt.plot(stepi[window - 1:], avg_lossi, label=f"Moving average ({window} batches)")
        plt.legend()
        plt.title("Optimization cycle")
        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.savefig("loss.png", dpi=150)  # keep a copy even if no window can be shown
        plt.show()

    def pca(self, M, k=2, extra=None):
        """Project the rows of M onto their first k principal components.
        The rows of `extra` (if given) are projected with the same mean and components,
        and returned as a third value."""
        M = M.detach()
        mean = M.mean(dim=0)
        U, S, Vh = torch.linalg.svd(M - mean, full_matrices=False)
        explained = (S**2 / (S**2).sum())[:k]
        pts = ((M - mean) @ Vh[:k].T).cpu().numpy()
        if extra is None:
            return pts, explained.cpu().numpy()
        return pts, explained.cpu().numpy(), ((extra.detach() - mean) @ Vh[:k].T).cpu().numpy()

    def plot_pca(self, context, mask, filename='embedding_pca.png', n_labels=15):
        """Visualize with PCA what the model sees when choosing the next move.
        context: list of block_size token ids (what the model was given)
        mask:    (n_encoding_tokens,) bool legal-move mask for the current board
        Both panels use the same PCA of C (the output space is C too, tied weights),
        with the position embeddings P0..P9 (P9 = most recent move) as black triangles.
        Left:  one point per move, the context moves highlighted.
        Right: the same points colored by the probability the model gives them as
               the NEXT move (legal moves only).
        The figure is saved to `filename` and closed (no blocking window)."""
        t = self.tokenizer
        mask = mask.to(self.device)

        # Next-move distribution: network logits with illegal moves ruled out (as in forward)
        with torch.no_grad():
            logits = self.forward(torch.tensor([context], device=self.device), mask[None])
            probs = F.softmax(logits, dim=-1)[0].cpu().numpy()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        pts, ev, ppts = self.pca(self.C, extra=self.P)

        def draw_positions(ax):
            ax.scatter(ppts[:, 0], ppts[:, 1], c='black', marker='^', s=50)
            for j, p in enumerate(ppts):
                ax.annotate(f'P{j}', p, fontsize=8)

        # Left: embedding space
        ax1.scatter(pts[:, 0], pts[:, 1], s=8, alpha=0.4)
        for i in context:
            if i == t.move_to_int['.']:
                continue  # padding before the game started
            ax1.scatter(pts[i, 0], pts[i, 1], c='red', s=40)
            ax1.annotate(t.int_to_move[i], pts[i], color='red')
        draw_positions(ax1)
        ax1.set_title(f'Embedding C and positions P (PCA, {ev.sum():.0%} variance)')

        # Right: the same space, colored by next-move probability
        legal = mask.cpu().numpy()
        ax2.scatter(pts[~legal, 0], pts[~legal, 1], s=8, c='lightgray')
        sc = ax2.scatter(pts[legal, 0], pts[legal, 1], s=30, c=probs[legal], cmap='viridis')
        for i in probs.argsort()[::-1][:n_labels]:
            ax2.annotate(t.int_to_move[i], pts[i], fontsize=8)
        draw_positions(ax2)
        fig.colorbar(sc, ax=ax2, label='P(next move)')
        ax2.set_title(f'Output space (= C, tied), context: {" ".join(t.decode(context))}')

        for ax in (ax1, ax2):
            ax.set_xlabel(f'PC1 ({ev[0]:.0%} of variance)')
            ax.set_ylabel(f'PC2 ({ev[1]:.0%} of variance)')

        plt.savefig(filename, dpi=150)
        plt.close(fig)

    def plot_similarity(self, context, mask, filename='embedding_similarity.png',
                        n_moves=30, n_neighbours=10, top_k=10, legal_only=False, center=True):
        """Cosine similarity in the input embedding C, and the model's top replies.
        context: list of block_size token ids (what the model was given)
        mask:    (n_encoding_tokens,) bool legal-move mask for the current board
        Left:  heat map of pairwise cosine similarity. Rows/columns are the context
               moves (blue) followed by the moves most similar to the model's context
               vector (mean of C[idx] + P over all positions, padding included, exactly
               as in forward()). The `n_neighbours` most
               similar ones are red and boxed. With `legal_only` the neighbours are
               picked among the moves that are legal now (context moves always shown).
               The row labels of non-context moves carry their similarity to the context.
               With `center` the mean embedding is subtracted from every vector first,
               which removes the direction all moves share after training (otherwise it
               inflates every similarity).
        Middle: the same kind of heat map, but the moves are ranked by the model's real
               score (legal moves only, the numbers are P(next move)), so the red/boxed
               ones are the top replies of the bar chart and you can see how they relate
               to each other and to the context in C.
        Right: bar chart of the `top_k` most probable next moves.
        All three are subplots of one figure, saved to `filename` and closed (no blocking window)."""
        t = self.tokenizer
        mask = mask.to(self.device)
        skip = {0, t.move_to_int['.']}   # <unk> and the padding marker are not real moves

        with torch.no_grad():
            logits = self.forward(torch.tensor([context], device=self.device), mask[None])
            probs = F.softmax(logits, dim=-1)[0].cpu()

            # Cosine similarity of every move to the vector the model actually builds from
            # the context in forward(): mean of (C[idx] + P) over all positions, padding included
            ctx = [i for i in dict.fromkeys(context) if i not in skip]   # distinct, in order
            x = (self.C[torch.tensor(context, device=self.device)] + self.P).mean(dim=0)
            shift = 0
            if center:
                real = [i for i in range(self.C.shape[0]) if i not in skip]
                shift = self.C[real].mean(dim=0)   # remove the direction shared by all moves
            E = self.C - shift
            Cn = F.normalize(E, dim=1)
            query = F.normalize(x - shift, dim=0)
            sim_to_ctx = Cn @ query
            order = [i for i in sim_to_ctx.argsort(descending=True).tolist()
                     if i not in skip and i not in ctx and (mask[i] or not legal_only)]
            rows = ctx + order[:n_moves - len(ctx)]

            # Middle panel: rank by the model's real score instead (what the bar chart uses),
            # legal moves only, so the top of the list = the top of the bar chart
            by_score = [i for i in probs.argsort(descending=True).tolist()
                        if i not in skip and i not in ctx and mask[i]]
            rows_score = ctx + by_score[:n_moves - len(ctx)]

        n_ctx = len(ctx)

        def draw_heatmap(ax, rows, numbers, title):
            """Pairwise cosine similarity of `rows`: context rows blue, the next
            `n_neighbours` red and boxed. Non-context row labels carry numbers[i]."""
            S = (Cn[rows] @ Cn[rows].T).cpu().numpy()
            im = ax.imshow(S, cmap='RdBu_r', vmin=-1, vmax=1)
            labels = [t.int_to_move[i] for i in rows]
            row_labels = [lab if k < n_ctx else f'{lab}  {numbers[i]:.2f}'
                          for k, (lab, i) in enumerate(zip(labels, rows))]
            ax.set_xticks(range(len(rows)), labels, rotation=90, fontsize=8)
            ax.set_yticks(range(len(rows)), row_labels, fontsize=8)
            for k, (xl, yl) in enumerate(zip(ax.get_xticklabels(), ax.get_yticklabels())):
                color = 'blue' if k < n_ctx else ('red' if k < n_ctx + n_neighbours else 'black')
                xl.set_color(color)
                yl.set_color(color)
            # Box around the neighbours (rows and columns)
            lo = n_ctx - 0.5
            ax.add_patch(plt.Rectangle((lo, -0.5), n_neighbours, len(rows), fill=False, ec='red', lw=1.5))
            ax.add_patch(plt.Rectangle((-0.5, lo), len(rows), n_neighbours, fill=False, ec='red', lw=1.5))
            fig.colorbar(im, ax=ax, label='cosine similarity between the moves', fraction=0.046)
            ax.set_title(title)

        # One figure, three subplots
        fig, (ax1, ax3, ax2) = plt.subplots(1, 3, figsize=(22, 6), gridspec_kw={'width_ratios': [1.3, 1.3, 1]})

        # Left: neighbours by cosine similarity to the context vector
        scope = ('legal moves' if legal_only else 'all moves') + (', centered' if center else '')
        draw_heatmap(ax1, rows, sim_to_ctx,
                     f'Ranked by cosine similarity to the context vector (number)\n'
                     f'blue = context, red/boxed = {n_neighbours} nearest ({scope})')

        # Middle: moves ranked by the model's real score
        draw_heatmap(ax3, rows_score, probs,
                     f'Ranked by the model\'s score (number = P(next move)), legal moves\n'
                     f'blue = context, red/boxed = top {n_neighbours} replies')

        # Right: top-k replies
        top = probs.argsort(descending=True)[:top_k].tolist()
        ax2.barh(range(len(top)), [probs[i].item() for i in top])
        ax2.set_yticks(range(len(top)), [t.int_to_move[i] for i in top])
        ax2.invert_yaxis()   # most probable on top
        ax2.set_xlabel('P(next move)')
        ax2.set_title(f'Top {top_k} replies after {" ".join(t.decode([i for i in context if i not in skip]))}')

        plt.tight_layout()
        plt.savefig(filename, dpi=150)
        plt.close(fig)

