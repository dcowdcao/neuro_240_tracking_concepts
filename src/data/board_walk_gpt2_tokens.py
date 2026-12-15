"""Board walks as GPT-2 token sequences (pre-registration 10, DRAFT: board maps with LoRA on GPT-2 small).

Square labels (primary design, David 2026-11-30): 64 BRAND-NEW tokens "<sq00>" ... "<sq63>" added to GPT-2's tokenizer
as special tokens (ids 50257 ... 50320), with freshly initialised embedding rows (src/models/gpt2_board_square_tokens.py).
They are meaningless symbols, as the square tokens of pre-registrations 02 / 07 were. Which square gets which new token
is the board code's seeded label permutation (`square_labels`, a different random assignment for every seed): square v
is written as "<sq{square_labels[v]:02d}>".

Direction words: GPT-2's ordinary single tokens " up", " down", " left", " right" (DIRECTIONS order). They name the
board's global directions, which is what they mean in English; keeping them lets pretraining contribute its notion of
direction, which is part of the question (does pretraining help?). New direction tokens are an option (DIRECTION_MODES).

A board sequence [BOS, s0, d1, (s1), ..., dL, sL] (src/data/generate_board_random_walks.py, sparse-observation format,
right-padded with the board BOS id) becomes [<|endoftext|>, <sq..>, " left", ..., <sq..>]: one GPT-2 token per board
token, padding dropped. Training targets (answer-only loss) = every shown square that follows a direction token, the
destination-node mask of pre-registrations 02 / 07.

Optional secondary arm (real-word labels): REAL_WORD_LABELS, 64 single-token English nouns (leading space), chosen to be
semantically unrelated to boards, positions, directions, numbers, colours, sizes, letters and ordered sets.
"""

from __future__ import annotations

import numpy as np

from src.data.board_topologies import DIRECTIONS
from src.data.generate_board_random_walks import BoardVocabulary

NUM_SQUARES = 64
SQUARE_TOKEN_STRINGS: tuple[str, ...] = tuple(f"<sq{index:02d}>" for index in range(NUM_SQUARES))
DIRECTION_WORDS: dict[str, str] = {"up": " up", "down": " down", "left": " left", "right": " right"}
NEW_DIRECTION_TOKEN_STRINGS: dict[str, str] = {direction: f"<dir_{direction}>" for direction in DIRECTIONS}
DIRECTION_MODES = ("english_words", "new_tokens")
LABEL_MODES = ("new_tokens", "real_words")

# Candidate real-word labels for the optional secondary arm. Concrete nouns from unrelated domains; no numbers, colours,
# sizes, letters, ordered sets (days, months), body parts, or spatial / board words (map, grid, square, corner, edge,
# north, top, left, ...). tests/test_board_lora_gpt2.py checks that every one is a single GPT-2 token with a leading space.
REAL_WORD_LABELS: tuple[str, ...] = (  # 76 candidates, all single tokens with GPT-2's tokenizer (checked 2026-11-30)
    " apple", " anchor", " basket", " bottle", " bread", " bridge", " button", " camera", " candle", " carpet",
    " castle", " cheese", " chicken", " church", " clock", " cloud", " coffee", " coin", " cotton", " desk",
    " doctor", " dragon", " engine", " farmer", " feather", " flower", " forest", " garden", " guitar", " hammer",
    " horse", " island", " jacket", " kitchen", " ladder", " lemon", " library", " machine", " market", " mirror",
    " monkey", " mountain", " needle", " ocean", " pencil", " piano", " pillow", " pocket", " potato", " rabbit",
    " river", " rocket", " saddle", " salt", " shoe", " soap", " spoon", " station", " sugar", " teacher",
    " tiger", " tunnel", " umbrella", " village", " violin", " wallet", " window", " bucket", " cabin", " carrot",
    " dolphin", " gravel", " harbor", " helmet", " jungle", " kettle",
)


def usable_real_word_labels(tokenizer, candidates: tuple[str, ...] = REAL_WORD_LABELS, count: int = NUM_SQUARES) -> list[str]:
    """The first `count` candidates that are single GPT-2 tokens (with the leading space); raises if too few."""
    usable = [word for word in candidates if len(tokenizer.encode(word)) == 1]
    if len(usable) < count:
        raise ValueError(f"only {len(usable)} single-token real-word labels, need {count}")
    return usable[:count]


def add_board_tokens_to_tokenizer(tokenizer, label_mode: str = "new_tokens", direction_mode: str = "english_words") -> dict:
    """Add the new tokens (if any) to `tokenizer` in place and return the id layout:
    {"square_token_ids": [64 GPT-2 ids, index = board node TOKEN id], "direction_token_ids": [4 ids, DIRECTIONS order],
     "new_token_ids": [ids added to the vocabulary], "bos_token_id": 50256, "vocab_size": len(tokenizer)}."""
    if label_mode not in LABEL_MODES or direction_mode not in DIRECTION_MODES:
        raise ValueError(f"label_mode must be one of {LABEL_MODES}, direction_mode one of {DIRECTION_MODES}")
    to_add = list(SQUARE_TOKEN_STRINGS) if label_mode == "new_tokens" else []
    if direction_mode == "new_tokens":
        to_add += [NEW_DIRECTION_TOKEN_STRINGS[d] for d in DIRECTIONS]
    vocabulary_before = len(tokenizer)
    if to_add:
        added = tokenizer.add_tokens(to_add, special_tokens=True)
        if added != len(to_add):
            raise ValueError(f"expected to add {len(to_add)} new tokens, the tokenizer added {added} (already present?)")
    new_token_ids = list(range(vocabulary_before, len(tokenizer)))
    if label_mode == "new_tokens":
        square_ids = tokenizer.convert_tokens_to_ids(list(SQUARE_TOKEN_STRINGS))
    else:
        square_ids = [tokenizer.encode(word)[0] for word in usable_real_word_labels(tokenizer)]
    if direction_mode == "new_tokens":
        direction_ids = tokenizer.convert_tokens_to_ids([NEW_DIRECTION_TOKEN_STRINGS[d] for d in DIRECTIONS])
    else:
        direction_ids = []
        for direction in DIRECTIONS:
            encoded = tokenizer.encode(DIRECTION_WORDS[direction])
            if len(encoded) != 1:
                raise ValueError(f"{DIRECTION_WORDS[direction]!r} is not a single GPT-2 token: {encoded}")
            direction_ids.append(encoded[0])
    if len(set(square_ids)) != NUM_SQUARES or set(square_ids) & set(direction_ids):
        raise ValueError("square and direction token ids must be 64 + 4 distinct ids")
    return {"square_token_ids": [int(i) for i in square_ids], "direction_token_ids": [int(i) for i in direction_ids],
            "new_token_ids": new_token_ids, "bos_token_id": int(tokenizer.bos_token_id), "vocab_size": len(tokenizer),
            "label_mode": label_mode, "direction_mode": direction_mode}


def board_to_gpt2_id_table(layout: dict, vocabulary: BoardVocabulary) -> np.ndarray:
    """[board vocab size] -> GPT-2 id: node token t -> square_token_ids[t]; direction -> its word; BOS -> <|endoftext|>."""
    table = np.full(vocabulary.vocab_size, -1, dtype=np.int64)
    table[: vocabulary.num_node_tokens] = layout["square_token_ids"]
    for index, direction in enumerate(DIRECTIONS):
        table[vocabulary.direction_token_ids[direction]] = layout["direction_token_ids"][index]
    table[vocabulary.bos_token_id] = layout["bos_token_id"]
    return table


def board_sequences_to_gpt2(board_sequences: np.ndarray, layout: dict, vocabulary: BoardVocabulary) -> tuple[list[list[int]], list[list[int]]]:
    """Right-padded board sequences -> (GPT-2 id lists without padding, target masks). A position is a target iff its
    token is a square that follows a direction token (the destination-node mask of pre-registrations 02 / 07)."""
    table = board_to_gpt2_id_table(layout, vocabulary)
    node_limit, direction_limit = vocabulary.num_node_tokens, vocabulary.num_node_tokens + len(DIRECTIONS)
    id_lists, masks = [], []
    for sequence in np.asarray(board_sequences):
        length = 1 + int((sequence[1:] != vocabulary.bos_token_id).sum())  # BOS at 0, padding = BOS after the end
        tokens = sequence[:length]
        is_square = tokens < node_limit
        previous_is_direction = np.zeros(length, dtype=bool)
        previous_is_direction[1:] = (tokens[:-1] >= node_limit) & (tokens[:-1] < direction_limit)
        id_lists.append(table[tokens].tolist())
        masks.append((is_square & previous_is_direction).astype(int).tolist())
    return id_lists, masks


def gpt2_id_to_board_node_token(layout: dict, vocab_size: int) -> np.ndarray:
    """[GPT-2 vocab] -> board node token id (0..63) for the 64 square tokens, -1 for every other token."""
    inverse = np.full(vocab_size, -1, dtype=np.int64)
    inverse[np.asarray(layout["square_token_ids"])] = np.arange(NUM_SQUARES)
    return inverse
