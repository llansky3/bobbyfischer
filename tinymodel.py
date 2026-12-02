from abc import ABC, abstractmethod

# Neural networks
import torch
import torch.nn.functional as F

# For making figures
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt # for making figures

class TinyModel(ABC):
    """Base class for tiny language model.""" 
    def __init__(self, name):
        self.name = name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.print_msg(f'using device: {self.device}')

        # For reproducibility 
        self.g = torch.Generator(device=self.device).manual_seed(11423223447) 

    def __str__(self):
        return f'{self.name}'

    def print_msg(self, msg):
        print(f'{self.name}: {msg}')

    def init_tensor(self, *shape):
        # Small random numbers keep the first training steps stable
        return torch.randn(shape, generator=self.g, device=self.device) * 0.1

    def zeros(self, *shape):
        return torch.zeros(shape, device=self.device)

    def full(self, value, *shape):
        return torch.full(shape, value, device=self.device)

    def randint(self, low, high, *shape):
        return torch.randint(low, high, shape, device=self.device)


class BobbyFisherModel(TinyModel):
    """Tiny model for Play chess like Bobby Fischer."""
    def __init__(self, X, Y, M, tokenizer):
        super().__init__('Bobby Fischer tiny model')
        self.X = torch.tensor(X).to(self.device) # inputs
        self.Y = torch.tensor(Y).to(self.device) # labels
        self.M = torch.stack(M).to(self.device)  # move biases: rules + material (N, n_encoding_tokens), float
        self.tokenizer = tokenizer
        self.print_msg(f'X, Y and M shapes: {self.X.shape}, {self.Y.shape}, {self.M.shape}')
        self.print_msg(f'using {tokenizer}')

        # --- Neural net ---
        #
        # A minimal transformer: one block, one attention head.
        #   token embedding + position embedding
        #   -> self-attention (+ residual connection)
        #   -> feed-forward network (+ residual connection)
        #   -> take the vector of the LAST position -> logits for the next move
        #

        self.block_size = 10             # context length: how many moves do we take to predict the next one?
        self.n_embedding = 32            # size of the vector representing each move
        n_ff = 4 * self.n_embedding      # hidden size of the feed-forward network

        # Embedding look-up (C)
        self.C   = self.init_tensor(self.tokenizer.n_encoding_tokens, self.n_embedding)  # token embedding: which move is it?
        self.P   = self.init_tensor(self.block_size, self.n_embedding)         # position embedding: where in the context is it?

        # Self-attention
        self.Wq  = self.init_tensor(self.n_embedding, self.n_embedding)        # attention: query ("what am I looking for?")
        self.Wk  = self.init_tensor(self.n_embedding, self.n_embedding)        # attention: key   ("what do I contain?")
        self.Wv  = self.init_tensor(self.n_embedding, self.n_embedding)        # attention: value ("what do I pass on?")

        # Feed-forward network
        self.Wf1 = self.init_tensor(self.n_embedding, n_ff)               # feed-forward: expand
        self.bf1 = self.zeros(n_ff)
        self.Wf2 = self.init_tensor(n_ff, self.n_embedding)               # feed-forward: shrink back
        self.bf2 = self.zeros(self.n_embedding)

        # Final layer vector -> score per possible move
        self.Wout = self.init_tensor(self.n_embedding, tokenizer.n_encoding_tokens)
        self.bout = self.zeros(tokenizer.n_encoding_tokens)

        # How much Fischer cares about material (learned)
        material_weight_init = 0.1 
        self.material_w = torch.tensor(material_weight_init, device=self.device)

        self.parameters = [
            self.C, 
            self.P, 
            self.Wq, 
            self.Wk, 
            self.Wv, 
            self.Wf1, 
            self.bf1, 
            self.Wf2,
            self.bf2,
            self.Wout,
            self.bout,
            self.material_w
        ]

        self.print_msg(f'number of parameters = {sum(p.nelement() for p in self.parameters)}')

        self.ILLEGAL = -1e9          # bias for illegal moves: practically zero probability



    def forward(self, idx, bias):
        """idx: (B, block_size) token ids, bias: (B, n_encoding_tokens) float
        -> logits (B, n_encoding_tokens), with illegal moves ruled out and
        material-losing moves penalized / material-winning moves rewarded"""
        # 1. Embed tokens and add their position
        x = self.C[idx] + self.P                                # (B, T, E)

        # 2. Self-attention: every move looks at all moves in the context
        q = x @ self.Wq                                         # (B, T, E)
        k = x @ self.Wk                                         # (B, T, E)
        v = x @ self.Wv                                         # (B, T, E)

        # (B, T, T) how much does i care about j
        scores = q @ k.transpose(1, 2) / self.n_embedding**0.5       
        weights = F.softmax(scores, dim=-1)              # each row sums to 1
        x = x + weights @ v                              # residual: add the attended info (B, T, E)

        # (No causal mask needed: the whole context is already the past,
        #  and we only use the last position's output below.)

        # 3. Feed-forward network: think about what was gathered, per position
        x = x + torch.relu(x @ self.Wf1 + self.bf1) @ self.Wf2 + self.bf2    # residual (B, T, E)

        # 4. Predict the next move from the last position
        logits = x[:, -1, :] @ self.Wout + self.bout               # (B, n_encoding_tokens)

        # 5. Apply the rules and the material prior: illegal moves get (practically)
        #    zero probability, and legal moves are shifted by how much material they
        #    win or lose. The network learns what is left: Fischer's preferences.
        legal = bias > self.ILLEGAL / 2
        return logits + torch.where(legal, self.material_w * bias, bias)


    def train(self):
        """Train the model."""

        for p in self.parameters:
            p.requires_grad = True

        lossi = []
        stepi = []

        print(f'{self.name}: training model [', end='')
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
        print(f'] Final batch Loss={loss.item():.4f}  Avg of last 1000 batches={avg_loss:.4f}  learned material_w={self.material_w.item():.3f}')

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

