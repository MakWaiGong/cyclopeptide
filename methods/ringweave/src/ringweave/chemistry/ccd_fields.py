"""Inspect a single raw CIF field without interpreting its chemical meaning.

This is not a CIF parser, source or identity verifier, or a route to a
ChemicalRecord. Use the appropriate parsing and provenance checks separately.
Both CIFRow and CIFField can be constructed directly by callers; construction
alone does not establish that either represents parsed or authentic data.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .ccd_cif import CIFRow


class CIFFieldState(Enum):
    """Syntax-level states; these names do not assign chemical meaning."""

    ABSENT = "absent"
    QUESTION_MARK = "question_mark"
    PERIOD = "period"
    VALUE = "value"


@dataclass(frozen=True)
class CIFField:
    """One requested tag and its unmodified token, if present.

    ``tag`` is the caller's requested spelling; ``source_tag`` is the spelling
    in the row, or None if absent. ``token`` is None only for an absent field
    in results returned by ``read_cif_field``. Direct construction does not
    validate this relationship, token syntax, source, or identity.

    For VALUE only, ``text`` lazily calls Gemmi's ``cif.as_string`` on the raw
    token; all other states return None without importing Gemmi. An empty
    decoded string remains an empty string, not a missing value. An unavailable
    Gemmi or a decoding error is propagated when ``text`` is accessed.
    """

    tag: str
    source_tag: Optional[str]
    state: CIFFieldState
    token: Optional[str]

    @property
    def text(self) -> Optional[str]:
        if self.state is not CIFFieldState.VALUE:
            return None
        from gemmi import cif

        return cif.as_string(self.token)


def read_cif_field(row: CIFRow, tag: str) -> CIFField:
    """Classify one tag in a CIFRow, matching tags case-insensitively.

    The row must have tuple fields containing pairs of strings, as declared by
    CIFRow. Duplicate tags anywhere in the row are rejected case-insensitively
    rather than silently selecting one. These structural checks do not parse or
    validate CIF token syntax, check provenance, or establish identity; callers
    must not treat a directly constructed row as a validated parse result.

    Exact bare ``?`` and ``.`` tokens are classified before any decoding. Quoted
    versions and every other present token are VALUE, including a token that
    Gemmi decodes to an empty string. No Gemmi dependency is needed to classify.
    """
    if not isinstance(row, CIFRow):
        raise TypeError("row must be a CIFRow")
    if type(tag) is not str:
        raise TypeError("tag must be a string")
    if type(row.fields) is not tuple:
        raise TypeError("row.fields must be a tuple")

    seen = set()
    match = None
    for pair in row.fields:
        if type(pair) is not tuple or len(pair) != 2:
            raise TypeError("each row field must be a pair tuple")
        name, token = pair
        if type(name) is not str or type(token) is not str:
            raise TypeError("field tags and tokens must be strings")
        key = name.lower()
        if key in seen:
            raise ValueError(f"duplicate CIF tag: {name!r}")
        seen.add(key)
        if key == tag.lower():
            match = (name, token)

    if match is None:
        return CIFField(tag, None, CIFFieldState.ABSENT, None)
    name, token = match
    if token == "?":
        state = CIFFieldState.QUESTION_MARK
    elif token == ".":
        state = CIFFieldState.PERIOD
    else:
        state = CIFFieldState.VALUE
    return CIFField(tag, name, state, token)
