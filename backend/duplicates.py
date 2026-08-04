"""O-6 — content fingerprinting for cross-wave duplicate detection.

The pure, dependency-free core of duplicate detection: given a page's text (and
optionally its bytes), produce two fingerprints, and compare fingerprints to decide
whether two pages are the same document.

**Two fingerprints, because a re-scan is not a re-copy.** An archive receives the
same document twice in two genuinely different ways, and only one of them is a byte
match:

* the same *file* re-delivered (a shared drive copied to SharePoint, then both
  handed over) — identical bytes, so a plain hash catches it; and
* the same *physical page* re-scanned — different bytes in every pixel, different
  OCR noise, but the same document. A hash-only check misses this entirely, which
  is why :func:`simhash` exists alongside :func:`content_hash`.

Design decisions worth stating
------------------------------

**SimHash over shingles, not a similarity library.** Near-duplicate detection is
implemented here in pure Python (:func:`simhash`) rather than by pulling in a
similarity/LSH dependency, for three reasons the O-6 story requires: it must be
deterministic across runs *and processes*, it must work with no network (G-2), and
it must add no runtime dependency. SimHash gives all three, and — the property that
actually matters at archive scale — it reduces "is this page like any of 2,000,000
prior pages?" to an indexed lookup on a bucket plus a Hamming distance over a
64-bit int, instead of an O(N) text comparison per page (AC-O6-9).

**Why the hash is over *normalized text*, not raw bytes.** ``source_file_id`` is
already the SHA-256 of the file's bytes (:func:`backend.ingest.compute_source_file_id`),
and page identity ``<source_file_id>#p<n>`` is already content-addressed — so a
byte-identical *re-delivery* is caught by F-3 idempotency before duplicate detection
is even consulted. What that byte hash cannot see is the same document arriving as a
different file: re-scanned, re-exported, or re-assembled into a different PDF. So
``content_hash`` here is the SHA-256 of the *normalized extracted text*, which is
stable across those transformations and is the level at which "the same document"
is a meaningful claim.

**Normalization is the whole accuracy story.** Both fingerprints are computed over
:func:`normalize_text` output, so the parameters below *are* the false-positive
knobs:

* case folding and whitespace collapsing — a re-scan differs in neither;
* punctuation stripped — OCR reads ``.``/``,``/``'`` inconsistently on the same
  glyphs, so keeping them would make a re-scan look like a different document;
* digits preserved — they carry the identity of a document (member numbers, dates,
  amounts). Stripping them would make two different members' otherwise-identical
  forms collide, which is the *dangerous* false positive: it would suppress a real
  document as a duplicate. This is the one normalization we deliberately do NOT do.

**Shingle width and threshold, and their effect on false positives.**
:data:`SHINGLE_SIZE` is 3 (word trigrams). Trigrams are long enough that boilerplate
alone — the letterhead and footer every form in a family shares — does not dominate
the fingerprint, and short enough to survive OCR dropping or mangling a word. With
unigrams, two different pages of the *same form type* would score as near-duplicates
because they share a vocabulary; with 5-grams, a single OCR error would break every
shingle containing it and a genuine re-scan would score as unrelated.

Similarity is ``1 - hamming(a, b) / 64``, so the configured
``settings.duplicates.near_threshold`` reads directly as "fraction of fingerprint
bits that agree". SimHash similarity is **not** a text-overlap ratio, so the
threshold was calibrated by measurement rather than intuition. Measured on a
~130-token pension-form page, mangling *n* words to simulate a re-scan's OCR
divergence (60 trials each):

=========================================  =============  =============
population                                 p05            median
=========================================  =============  =============
identical text                             1.000          1.000
re-scan, 1 word mangled                    0.891          0.938
re-scan, 2 words                           0.844          0.906
re-scan, 3–5 words                         0.797          0.875–0.891
re-scan, 12 words                          0.703          0.781
**same form, different member** (max)      —              0.773 (max 0.875)
unrelated document type                    —              ≈0.59
=========================================  =============  =============

**The two populations genuinely overlap**, and that is the honest constraint rather
than a tuning failure: a 2-word re-scan can score 0.844 while two members' copies of
the same form reach 0.875. At this page length no threshold both catches every
re-scan and never confuses same-template pages. The trade, over re-scans of up to 5
mangled words:

===========  ======  ==================
threshold    recall  false positives
===========  ======  ==================
0.84         83%     20%
0.86         70%     10%
**0.88**     62%     **0%**
0.90         50%     0%
===========  ======  ==================

**0.88 is the lowest threshold with no false positives**, and precision is the side
to err on, because the two error modes are not symmetric:

* A **missed** near-duplicate costs little — the page classifies and files normally,
  and a byte-identical redelivery of it is still caught exactly by
  :func:`content_hash`. Near matching is the *additional* net for re-scans, not the
  only one.
* A **false** positive holds a genuine, unrelated member's document for review as a
  duplicate of someone else's. That wastes reviewer time and, worse, teaches
  reviewers to distrust the flag.

So the default catches the typical single-word-divergence re-scan (median 0.938)
while staying clear of the same-form band. Lowering toward 0.84 buys recall on
heavily-degraded scans at the cost of flagging same-template pages; raising toward
1.0 approaches exact-matching-only behaviour. Longer pages separate more cleanly
than this fixture, since a fixed number of OCR errors perturbs proportionally fewer
shingles.

A flagged page is always routed to a human and never dropped, so even a false
positive costs reviewer time rather than a lost document.

**Short pages are refused, not guessed at.** A page with fewer than
:data:`MIN_TOKENS_FOR_NEAR` tokens produces no near-hash (``None``): with a handful
of tokens the fingerprint is dominated by whichever few shingles exist, and nearly
every mostly-blank page would collide with every other. Blank and near-blank pages
are exactly the population where that happens, so they get exact matching only.
This module reports that as "no near fingerprint", never as "no match".
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

#: Fingerprint width in bits. 64 is the standard SimHash width and the reason a
#: comparison is a single integer XOR + popcount: it fits a signed 64-bit column on
#: both engines, so the bucket index below is an ordinary integer index.
SIMHASH_BITS = 64

#: Words per shingle (see the module docstring for why 3 and not 1 or 5).
SHINGLE_SIZE = 3

#: Below this token count a page gets no near-hash — too little text for a
#: fingerprint to mean anything (see the module docstring).
MIN_TOKENS_FOR_NEAR = SHINGLE_SIZE * 4  # 12 tokens

#: Leading bits used as the candidate bucket. The lookup fetches only fingerprints
#: sharing these bits and then compares by Hamming distance, so the candidate set
#: stays small instead of being "every fingerprint ever recorded" (AC-O6-9). 16 bits
#: partitions the corpus 65,536 ways: at 2M pages that is ~30 candidates per bucket.
#:
#: The trade-off is explicit: bucketing by a *prefix* means two near-duplicates whose
#: fingerprints differ within the leading bits land in different buckets and are not
#: compared. That is why :func:`bucket_probes` also probes the single-bit neighbours
#: of the prefix — it recovers the common case (one flipped leading bit) at a bounded
#: 17-query cost, instead of either scanning everything or silently missing matches.
BUCKET_BITS = 16

_WORD_RE = re.compile(r"[0-9a-z]+")


def normalize_text(text: str) -> str:
    """Canonical text form both fingerprints are computed over.

    Unicode-normalized (NFKD, so a ligature or full-width digit matches its plain
    form), case-folded, punctuation dropped, whitespace collapsed. Digits are
    **kept** — they carry document identity (see the module docstring).

    Deterministic and pure: the same input always yields the same output, in any
    process, on any platform. That is what makes a fingerprint comparable across
    runs, waves, and machines rather than only within one process.
    """
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    # Drop combining marks left by NFKD so "é" and "e" fingerprint alike — OCR
    # reports accents inconsistently on the same glyph.
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(_WORD_RE.findall(stripped.casefold()))


def tokens(text: str) -> list[str]:
    """Normalized word tokens of ``text`` (the shingle input)."""
    normalized = normalize_text(text)
    return normalized.split() if normalized else []


def content_hash(text: str, *, extra: bytes | None = None) -> str:
    """SHA-256 of the page's normalized text — the **exact**-duplicate fingerprint.

    Two pages share a content hash when their text is identical after
    normalization, which is the level at which "the same document" survives being
    re-exported or re-assembled into a different PDF (see the module docstring for
    why this is not a hash of the raw bytes).

    ``extra`` mixes in additional bytes for callers that want the page image or raw
    bytes to participate. Unused by the pipeline today — the text hash is the
    cross-wave fingerprint — and namespaced separately so adding it later cannot
    silently change hashes already recorded.
    """
    digest = hashlib.sha256()
    digest.update(b"docsort/o6/text/v1\x00")
    digest.update(normalize_text(text).encode("utf-8"))
    if extra:
        digest.update(b"\x00extra\x00")
        digest.update(extra)
    return digest.hexdigest()


def _shingles(token_list: list[str]) -> list[str]:
    """Overlapping word n-grams of width :data:`SHINGLE_SIZE`.

    A token list shorter than the shingle width yields the whole list as one
    shingle, so a very short page still produces *some* feature rather than none —
    though :func:`simhash` refuses such pages anyway (:data:`MIN_TOKENS_FOR_NEAR`).
    """
    if len(token_list) < SHINGLE_SIZE:
        return [" ".join(token_list)] if token_list else []
    return [
        " ".join(token_list[i : i + SHINGLE_SIZE])
        for i in range(len(token_list) - SHINGLE_SIZE + 1)
    ]


def simhash(text: str) -> int | None:
    """SimHash of ``text`` as a 64-bit int, or ``None`` if the page is too short.

    Charikar's SimHash over word-trigram shingles: each shingle is hashed, and each
    of the 64 bit positions accumulates +1 or -1 per shingle according to that
    shingle's bit. The sign of each accumulator becomes the output bit. The result
    is a *locality-sensitive* fingerprint — similar text yields fingerprints that
    differ in few bits — which is what makes near-duplicate detection an indexed
    lookup rather than a text comparison (see the module docstring).

    Weighting is by shingle multiplicity: a shingle occurring three times votes
    three times, so repeated boilerplate does not count the same as a phrase that
    appears once. Uses BLAKE2b (stdlib, fixed algorithm — not :func:`hash`, whose
    randomized seeding would make the fingerprint differ *between processes* and
    break every cross-run comparison this feature depends on).

    Returns ``None`` for a page with fewer than :data:`MIN_TOKENS_FOR_NEAR` tokens:
    a fingerprint over a handful of shingles collides with everything, and blank
    pages are precisely that population.
    """
    token_list = tokens(text)
    if len(token_list) < MIN_TOKENS_FOR_NEAR:
        return None
    shingles = _shingles(token_list)
    if not shingles:
        return None

    counters = [0] * SIMHASH_BITS
    for shingle in shingles:
        # 8 bytes = exactly SIMHASH_BITS, big-endian so bit 63 is the first byte's
        # high bit — a fixed, documented layout, since the bucket prefix below
        # depends on which end "leading bits" refers to.
        h = int.from_bytes(
            hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big"
        )
        for bit in range(SIMHASH_BITS):
            if h >> bit & 1:
                counters[bit] += 1
            else:
                counters[bit] -= 1

    fingerprint = 0
    for bit in range(SIMHASH_BITS):
        # A tie (counter == 0) resolves to 0 deterministically. Arbitrary but
        # consistent, which is all a fingerprint needs.
        if counters[bit] > 0:
            fingerprint |= 1 << bit
    return fingerprint


def hamming_distance(a: int, b: int) -> int:
    """Number of differing bits between two fingerprints (0..64)."""
    return int(a ^ b).bit_count()


def similarity(a: int, b: int) -> float:
    """Fingerprint agreement as a 0..1 fraction — ``1 - hamming/64``.

    This is the number compared against ``settings.duplicates.near_threshold``, so
    the threshold reads as "fraction of fingerprint bits that must agree". It is a
    *fingerprint* similarity, not a text-overlap ratio; see the module docstring for
    how the two relate and how to calibrate the threshold.
    """
    return 1.0 - hamming_distance(a, b) / SIMHASH_BITS


def to_signed64(value: int) -> int:
    """Reinterpret an unsigned 64-bit fingerprint as signed, for storage.

    SimHash is naturally *unsigned* — it is a bit vector, and every operation on it
    here (shift, XOR, popcount) reads more clearly that way. SQL ``BIGINT`` is
    *signed*, though, so a fingerprint with its top bit set exceeds
    ``2**63 - 1`` and the driver rejects it with ``OverflowError``. Roughly half of
    all fingerprints have that bit set, so this is the common case, not an edge one.

    Conversion therefore happens at the storage boundary only (here and
    :func:`from_signed64`), leaving the algorithm unsigned throughout. The mapping is
    the standard two's-complement reinterpretation: it is exactly reversible and
    order-preserving *within* each sign, and since we only ever compare fingerprints
    by equality of bucket and by Hamming distance after converting back, the sign
    representation never affects a match.
    """
    return value - (1 << 64) if value >= (1 << 63) else value


def from_signed64(value: int) -> int:
    """Inverse of :func:`to_signed64` — recover the unsigned fingerprint."""
    return value + (1 << 64) if value < 0 else value


def bucket_of(fingerprint: int, *, bits: int = BUCKET_BITS) -> int:
    """The indexed candidate bucket for a fingerprint: its ``bits`` leading bits.

    Stored as a plain integer column with an index, so the near-duplicate lookup is
    an index hit on equality rather than a scan (AC-O6-9).
    """
    return fingerprint >> (SIMHASH_BITS - bits)


def bucket_probes(fingerprint: int, *, bits: int = BUCKET_BITS) -> list[int]:
    """The buckets to query for ``fingerprint``: its own, plus 1-bit neighbours.

    Prefix bucketing alone misses a near-duplicate whose fingerprint differs inside
    the leading bits. Probing each single-bit variant of the prefix recovers that
    case at a **bounded** cost — ``bits + 1`` bucket values in ONE indexed
    ``IN (...)`` query, independent of corpus size — which keeps the lookup O(log N)
    rather than either O(N) (scan everything) or lossy (own bucket only).

    Deliberately not exhaustive: a pair differing in two or more *leading* bits is
    not compared. Recall is traded for a hard latency bound, and the trade is stated
    here rather than being an unstated limitation of the index.
    """
    own = bucket_of(fingerprint, bits=bits)
    return [own, *(own ^ (1 << i) for i in range(bits))]


@dataclass(frozen=True)
class Fingerprint:
    """A page's computed fingerprints, ready to record or look up.

    ``near_hash``/``near_bucket`` are ``None`` together for a page with too little
    text to fingerprint (:data:`MIN_TOKENS_FOR_NEAR`) — such a page still gets exact
    matching via ``content_hash``, it simply cannot participate in near matching.
    """

    content_hash: str
    near_hash: int | None
    near_bucket: int | None

    @property
    def has_near(self) -> bool:
        return self.near_hash is not None


def fingerprint_text(text: str, *, extra: bytes | None = None) -> Fingerprint:
    """Compute both fingerprints for a page's text in one call.

    THE entry point every caller uses, so "how a page is fingerprinted" has exactly
    one definition and the recorded hashes can never depend on which caller wrote
    them.
    """
    near = simhash(text)
    return Fingerprint(
        content_hash=content_hash(text, extra=extra),
        near_hash=near,
        near_bucket=None if near is None else bucket_of(near),
    )
