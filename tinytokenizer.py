from abc import ABC, abstractmethod


class TinyTokenizer(ABC):
    """Base class for tiny tokenizers."""
    def __init__(self, name):
        """Tokenizer sub-classes must implement this method."""
        self.name = name

    @abstractmethod
    def encode(self):
        """Tokenizer sub-classes must implement this method."""
        pass

    @abstractmethod 
    def decode(self):
        """Tokenizer sub-classes must implement this method."""
        pass

    def __str__(self):
        return f'{self.name}'

    def print_msg(self, msg):
        print(f'{self.name}: {msg}')

class ChessTokenizer(TinyTokenizer):
    """Tokenizer for chess games using PGN data."""
    def __init__(self, pgn_data):
        super().__init__('Chess tokenizer')
        self.move_to_int = {"<unk>": 0}
        self.int_to_move = {0: "<unk>"}
        next_id = 1
        for pgn_moves in pgn_data:
            for move in pgn_moves.split():
                if move not in self.move_to_int:
                    self.move_to_int[move] = next_id
                    self.int_to_move[next_id] = move
                    next_id += 1
        self.n_encoding_tokens = len(self.move_to_int)
        self.print_msg(f'vocabulary of size={self.n_encoding_tokens} created!')
        # print(f"Move to Int Mapping: {move_to_int}")
        # print(f"Int to Move Mapping: {int_to_move}")

    def encode(self, pgn_moves):
        """Converts move string to its integer token."""
        # .get() returns the value for 'move_str', or the <unk> token (0) if not found.
        return [self.move_to_int.get(move, 0) for move in pgn_moves.split()]

    def decode(self, pgn_tokens):
        """Converts an integer tokens back to its move string."""
        # .get() returns the move for 'token', or the <unk> string if not found.
        return [self.int_to_move.get(token, "<unk>") for token in pgn_tokens] 
   