"""Editable token model.

Corruption rules change or move tokens, and "render" turns them back into text.
"""

from dataclasses import dataclass, field

CLOSING = set(".,!?;:)]}”»%")
OPENING = set("([{“«")


@dataclass
class Token:
    id: int
    text: str
    lemma: str
    upos: str
    feats: dict
    head: int
    deprel: str
    space_after: str = " "


@dataclass
class Sentence:
    tokens: list[Token]
    trailing: str = ""  # whitespace between this sentence and the next
    touched: set[int] = field(
        default_factory=set
    )  # ids edited by a rule; later rules leave them alone

    def by_id(self, token_id: int) -> Token | None:
        return next((t for t in self.tokens if t.id == token_id), None)

    def position(self, token: Token) -> int:
        return self.tokens.index(token)

    def children(self, token: Token) -> list[Token]:
        return [t for t in self.tokens if t.head == token.id]

    def free_tokens(self, upos: set[str] | None = None) -> list[Token]:
        return [
            t for t in self.tokens if t.id not in self.touched and (upos is None or t.upos in upos)
        ]

    def subtree_positions(self, token: Token) -> list[int]:
        subtree_ids = {token.id}
        pending = [token]
        while pending:
            for child in self.children(pending.pop()):
                if child.id not in subtree_ids:
                    subtree_ids.add(child.id)
                    pending.append(child)
        return [index for index, word in enumerate(self.tokens) if word.id in subtree_ids]

    def finite_verb(self, head: Token) -> Token | None:
        """The finite verb of the clause headed by `head` (the head itself, or its aux/copula)."""
        if head.feats.get("VerbForm") == "Fin":
            return head
        for child in self.children(head):
            if child.deprel in ("aux", "cop") and child.feats.get("VerbForm") == "Fin":
                return child
        return None

    def replace(self, token: Token, new_text: str) -> None:
        token.text = match_case(new_text, token.text)
        self.touched.add(token.id)

    def move(self, token: Token, new_index: int) -> None:
        """Move `token` to `new_index` (an index into the list after the token is removed)."""
        self.tokens.remove(token)
        self.tokens.insert(new_index, token)
        self.touched.add(token.id)

    def delete(self, token: Token) -> None:
        self.tokens.remove(token)
        self.touched.add(token.id)


def match_case(new: str, old: str) -> str:
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


def from_annotation(text: str, sentences: list[list[dict]]) -> list[Sentence]:
    """Build Sentences from Stanza word dicts, keeping the original whitespace."""
    out = []
    for si, words in enumerate(sentences):
        tokens = [
            Token(**{k: w[k] for k in ("id", "text", "lemma", "upos", "feats", "head", "deprel")})
            for w in words
        ]
        for i, w in enumerate(words[:-1]):
            tokens[i].space_after = text[w["end"] : words[i + 1]["start"]]
        tokens[-1].space_after = ""
        trailing = (
            text[words[-1]["end"] : sentences[si + 1][0]["start"]]
            if si + 1 < len(sentences)
            else ""
        )
        out.append(Sentence(tokens, trailing))
    return out


def _separator(token: Token, nxt: Token) -> str:
    if nxt.id == token.id + 1:  # still in the original order: keep the original whitespace
        return token.space_after
    if nxt.text[:1] in CLOSING or token.text[-1:] in OPENING:
        return ""
    return " "


def render(sentences: list[Sentence]) -> str:
    parts = []
    for sentence in sentences:
        for token, nxt in zip(sentence.tokens, sentence.tokens[1:]):
            parts += [token.text, _separator(token, nxt)]
        parts += [sentence.tokens[-1].text, sentence.trailing]
    return "".join(parts).strip()
