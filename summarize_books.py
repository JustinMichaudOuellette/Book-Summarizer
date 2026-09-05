#!/usr/bin/env python3
"""Summarize books (.txt) in a folder using Ollama and write results to a spreadsheet.

For each book the FULL text is fed to the model (mistral-nemo:12b by default).
The raw text is first preprocessed: leading spaces are removed from each
line, blank-line runs collapse into a single paragraph separator, and
leading/trailing blank lines are dropped.
Books that fit in the context window are summarized in one shot; bigger books
are split into passages (~--chunk-size tokens, default 45000, near the safe
limit), each summarized in 300-400 French words, then the passage summaries
are merged into the final ~500-word summary plus a 1-10 score.  The final
reply is stored in the output spreadsheet (column "llm output") and shown
on screen.

Usage examples:
  python summarize_books.py "Africa"                 # all books
  python summarize_books.py "Africa" -n 5            # only 5 books
  python summarize_books.py "Africa" -n 5 --verbose  # show timing + raw replies
  python summarize_books.py "Africa" --fast          # fast mode: one call per book
  python summarize_books.py "Africa" --retries 5     # up to 5 attempts per model call
  python summarize_books.py . --validate             # check the output file and prune bad rows

Fast mode (--fast) trades depth for speed: each book is sent to the model in
a SINGLE call, using only the start of the book (the first ~--chunk-size
tokens, cut at a paragraph boundary).  The prompt asks for a French summary
of at least 100 words (no upper limit and no score line), written as ONE
paragraph.  The reply is checked for error-looking content, emptiness,
insufficient length (below 100 words), signs that the book text was echoed
back (too many blank lines), signs that the model is stuck repeating
itself (its own last 15 chars reappearing more than 5 times), and signs that
it is a hallucination about a different book (several capitalized words with
no occurrence in the book text).  Bad replies are retried up to the
--retries attempt count (default 3); the chunk/merge pipeline and the
expansion step are skipped entirely.  If every attempt is still too short,
the longest reply is kept with a warning instead of failing the book, as
long as it reaches the 50-word floor that --validate also enforces; below
that the book fails.  In fast mode a failed book is NOT written to the output
file at all (it keeps no "[ERROR]" row), so it is retried on the next run.

If the output file already exists, books already present in it (with a real
reply, not "[ERROR]") are skipped automatically; re-running picks up where
the previous run stopped.  Failed books are retried.  The -n limit counts
only books not yet in the output file and takes the LAST N of them in sorted
order, so re-running with the same -n analyzes the next N unprocessed books
instead of re-skipping the already-processed ones.

Press ESC at any time to stop (Ctrl-C also works); the current book is not
recorded and will be retried on the next run.

Each result is printed on screen AND written to the output file (saved after
every book, so progress survives a crash).  For chunked books, every passage
summary is also shown in full on screen, followed by the merged final
summary.
In every mode each reply is validated BEFORE it is stored: error-looking,
empty, too-short, and hallucinated replies (several capitalized words absent
from the book text) are rejected and retried, so bad entries are not written
to the output file.  A reply that never reaches the 50-word floor (the same
minimum --validate enforces) is not stored either: the book fails and is
retried on the next run instead of polluting the file.  Run with --validate
to re-check existing rows and prune the bad ones.  A rejected reply is
retried up to --retries times: the first retry
re-asks the identical prompt (a true rollback, no feedback about the
failure), later retries append a corrective note, and the sampling
temperature rises with each attempt so the re-asks actually differ.
Spreadsheet columns: file path, llm output (the model's full plain-text
reply).  The output is an .xlsx workbook (openpyxl), one row per book, with
the same two columns the old CSV had.

The prompt sent to the model is written in French and asks for a ~500-word
summary of the book plus a score from 1 to 10, both in French.  Each passage
summary is 300-400 words.  Books too big for the context window are never
truncated: they are chunked and the chunk summaries are merged.

Context notes (16 GB VRAM): the default --num-ctx 49152 keeps the model stable
on this GPU.  Larger values (e.g. 131072) offload layers to CPU and can make
the ollama runner crash, which looks like the program being stuck.  To shrink
the KV cache so more layers fit on the GPU, restart the ollama server with
OLLAMA_KV_CACHE_TYPE=q8_0.
"""

import argparse
import bisect
import math
import os
import re
import sys
import threading
import time
import traceback
import unicodedata
from pathlib import Path

import httpx
import ollama
import openpyxl

DEFAULT_MODEL = "mistral-nemo:12b"
DEFAULT_NUM_CTX = 49152        # fits 16 GB VRAM with headroom (weights ~7 GB + f16 KV)
DEFAULT_CHUNK_SIZE = 45000     # ~safe limit: num_ctx(49152) - answer reserve(2500) - margin
SUMMARY_WORDS = 500
MIN_SUMMARY_WORDS = 350        # below this, ask the model for a longer summary
MERGE_MIN_WORDS = MIN_SUMMARY_WORDS + 100   # the merge prompt asks for at least this
                                             # many words: a bit more than the cutoff
CHARS_PER_TOKEN = 3.5          # conservative estimate for French/English prose
ANSWER_TOKEN_RESERVE = 2500    # tokens reserved for the model's answer
VERBOSE = False                # set by --verbose
NO_PROMPT_CACHE = False        # set by --no-prompt-cache
CALL_TIMEOUT = 600             # per-call timeout (set from --timeout)
MAX_ATTEMPTS = 3               # per-call attempts incl. the first (set from --retries)
MAX_OUTPUT_TOKENS = 1500       # hard cap on reply length: stops runaway generations
RETRY_TEMPERATURE_START = 0.3  # sampling temperature for the first attempt
RETRY_TEMPERATURE_STEP = 0.2   # added per retry so re-asks actually differ
RETRY_TEMPERATURE_MAX = 0.8    # cap: beyond this sampling gets too noisy
STOP_REQUESTED = False         # set by the ESC watcher thread


class StopRequested(BaseException):
    """Raised when the user presses ESC; BaseException so per-book
    `except Exception` handlers do not swallow it."""


def raise_if_stop():
    if STOP_REQUESTED:
        raise StopRequested()


def _esc_watcher():
    """Poll the console for the ESC key; sets STOP_REQUESTED when pressed."""
    global STOP_REQUESTED
    try:
        import msvcrt
    except ImportError:
        return
    try:
        while not STOP_REQUESTED:
            if msvcrt.kbhit():
                if msvcrt.getch() == b"\x1b":  # ESC
                    STOP_REQUESTED = True
                    print("\nESC pressed - stopping...", file=sys.stderr)
                    return
            time.sleep(0.1)
    except Exception:
        pass  # not a real console: fall back to Ctrl-C


def start_esc_watcher():
    """Start the ESC watcher if we are attached to a Windows console."""
    if not sys.stdin.isatty():
        return
    try:
        import msvcrt  # noqa: F401 - availability probe
    except ImportError:
        return
    threading.Thread(target=_esc_watcher, daemon=True).start()
    print("Press ESC at any time to stop.", file=sys.stderr)
# Fallback only used when a model does not expose its context length and the
# user asks for auto-detection (--num-ctx 0).  Deliberately the documented
# safe default: 131072 would offload layers to CPU and can crash the ollama
# runner on this GPU.
DEFAULT_FALLBACK_CONTEXT = DEFAULT_NUM_CTX


def detect_context_length(client, model, num_ctx):
    """Return the model's context window length, or the user override."""
    if num_ctx:
        return num_ctx
    try:
        info = client.show(model)  # pydantic ShowResponse
        model_info = getattr(info, "model_info", None) or {}
        ctx = model_info.get("llama.context_length")
        if ctx:
            return int(ctx)
    except Exception as exc:  # model not present yet or API hiccup
        print(f"  warning: could not read context length for {model}: {exc}", file=sys.stderr)
    print(
        f"  warning: context length not exposed for {model}, using "
        f"{DEFAULT_FALLBACK_CONTEXT} (the safe default; override with --num-ctx)",
        file=sys.stderr,
    )
    return DEFAULT_FALLBACK_CONTEXT


SYSTEM_PROMPT = (
    "Vous êtes un critique littéraire. On vous donne le texte intégral d'un livre. "
    f"Rédigez un résumé détaillé d'environ {SUMMARY_WORDS} mots (au moins 450) en français, "
    "couvrant les points essentiels du livre. Terminez votre réponse par une note de 1 à 10 "
    "évaluant la qualité du livre, sur une ligne séparée, par exemple : « Note : 8/10 ». "
    "N'utilisez pas de JSON. Ne citez pas le texte du livre."
)


CHUNK_WORDS_MIN, CHUNK_WORDS_MAX = 300, 400   # per-chunk summary length (French)
MIN_CHUNK_WORDS = 100                         # below this a chunk reply is retried

CHUNK_SYSTEM_PROMPT = (
    "Vous êtes un critique littéraire. On vous donne un passage d'un livre. "
    f"Rédigez un résumé de CE passage en français, de {CHUNK_WORDS_MIN} à {CHUNK_WORDS_MAX} mots. "
    "Couvrez les points essentiels du passage. N'utilisez pas de JSON. Ne citez pas le texte du livre."
)

MERGE_SYSTEM_PROMPT = (
    "Vous êtes un critique littéraire. On vous donne les résumés de tous les passages d'un livre. "
    f"Rédigez un résumé final DÉTAILLÉ du livre ENTIER en français, d'au moins {MERGE_MIN_WORDS} "
    f"mots (idéalement environ {SUMMARY_WORDS}). Couvrez TOUS les passages fournis, pas seulement "
    "les premiers, et structurez votre texte en plusieurs paragraphes (début, développement, fin). "
    "Terminez votre réponse par une note de 1 à 10 évaluant la qualité du livre, sur une ligne "
    "séparée, par exemple : « Note : 8/10 ». N'utilisez pas de JSON."
)

CHUNK_CORRECTIVE_NOTE = (
    " Votre réponse précédente était vide ou trop courte. Rédigez un résumé de CE passage en "
    f"français, de {CHUNK_WORDS_MIN} à {CHUNK_WORDS_MAX} mots. N'utilisez pas de JSON, ne citez "
    "pas le texte du passage, ne mentionnez aucun nom ou fait absent de ce passage."
)

MERGE_CORRECTIVE_NOTE = (
    f" Votre réponse précédente était vide ou trop courte (moins de {MERGE_MIN_WORDS} mots). "
    f"Rédigez un résumé final du livre ENTIER beaucoup plus long en français : au moins "
    f"{MERGE_MIN_WORDS} mots, idéalement environ {SUMMARY_WORDS}. Développez chaque partie du "
    "livre en plusieurs paragraphes et terminez par une note de 1 à 10 sur une ligne séparée, "
    "par exemple : « Note : 8/10 ». N'utilisez pas de JSON, ne mentionnez aucun nom ou fait "
    "absent du texte fourni."
)

# Fast-mode reply requirements: at least FAST_MIN_WORDS words (a real summary
# cannot be a one-liner) and a single paragraph.  A reply that echoes the book
# text back keeps the input's paragraph breaks, i.e. one empty line per
# paragraph; more than FAST_MAX_EMPTY_LINES empty lines is almost certainly
# the book text, not a summary.
FAST_MIN_WORDS = 50
FAST_MAX_EMPTY_LINES = 5
# Absolute floor for anything written to the output file: --validate prunes
# replies below this many words, so write-time validation must never store
# one (see _run_retries `floor`).  Same value as fast mode's minimum.
VALIDATE_MIN_WORDS = 50
# A fast-mode reply whose last 15 chars reappear more than 5 times in the
# whole reply is almost certainly the model stuck looping the same text over
# and over instead of summarizing.
FAST_REPEAT_TAIL_CHARS = 15
FAST_REPEAT_MAX_COUNT = 5
# A reply that mentions several capitalized words with no occurrence anywhere
# in the book text is almost certainly a hallucination: the model summarized a
# different book (e.g. its title and author's name).  Sentence-initial words
# are excluded (positional capitals are not evidence), matching is
# diacritic-insensitive, and the threshold leaves room for legitimate extra
# names (an author's full name, a referenced character, a century variant).
# Shared by the fast-mode validator, the full-mode validators, and --validate.
GROUND_ABSENT_MIN = 3
# Common French words that are not hallucination evidence: they appear in
# almost any summary of almost any book.  Normed to lowercase, diacritics
# stripped, before comparison (same normalization as the book text).
_GROUND_STOP = frozenset(
    _word
    for _word in (
        "le la les un une des de du et ou ou a au aux en dans sur pour par avec sans sous ce cet cette ces "
        "il elle ils elles je tu nous vous on se son sa ses leur leurs mon ma mes ton ta tes notre nos votre "
        "vos qui que quoi dont ou est sont etait etaient etre avoir a ont ete sera serai fut eu plus moins "
        "tres peu beaucoup aussi donc mais si ne pas n non oui tout tous toute toutes rien quelqu chose quel "
        "quelle quels quelles comme entre vers chez apres avant pendant depuis chaque autre autres meme memes "
        "seul seule seuls seules nouveau nouvelle nouveaux nouvelles grand grande grands petites petit petite "
        "petits bien mal encore alors ainsi cela ca ceci la ou quand pourquoi comment temps jour jours fois "
        "chose choses homme hommes femme femmes vie livre livres histoire auteur ecrit ecrite texte textes "
        "roman romans chapitre chapitres passage passages partie parties debut fin milieu premier premiere "
        "derniere dernier personne personnes pays monde annees annee mois semaine journee soir matin nuit "
        "an ans siecle siecles epoque sujets sujet theme themes propos contenu contenus fait faits point "
        "points sens direction facon maniere exemple exemples cas generale particulier suivants diverse "
        "divers certains certaines certaine quelques plusieurs chacun chacune chaque nombre nombreux "
        "nombreuse nombreuses trop assez environ pres loin haut bas gauche droite devant derriere dessus "
        "dessous dedans dehors vers chez afin ainsi alors donc car or mais pourtant cependant toutefois "
        "neanmoins tandis puisque comme lorsque quand si soit voici voila l'histoire l'auteur l'ecrivain "
        "l'oeuvre l'ouvrage l'homme l'ecrit l'ancien l'avenir xix xixe xviie xviiie xixeme siecles "
    ).split()
)

FAST_SYSTEM_PROMPT = (
    "Vous êtes un critique littéraire. On vous donne le début d'un livre. "
    "Rédigez un résumé de CE livre en français, en vous basant sur ce début, "
    f"d'au moins {FAST_MIN_WORDS} mots. "
    "Rédigez votre réponse en UN SEUL paragraphe, sans ligne vide, et ne recopiez pas le texte "
    "du livre. N'utilisez pas de JSON."
)

FAST_CORRECTIVE_NOTE = (
    f" Votre réponse précédente était vide, trop courte (moins de {FAST_MIN_WORDS} mots), "
    "ressemblait à une erreur, recopiait le texte du livre, ou mentionnait des noms absents "
    "de ce texte (probable résumé d'un autre livre). Rédigez un résumé du livre en français, "
    f"en vous basant UNIQUEMENT sur le début fourni, d'au moins {FAST_MIN_WORDS} mots, en "
    "UN SEUL paragraphe sans ligne vide. N'utilisez pas de JSON, ne recopiez pas le texte du "
    "livre, ne mentionnez aucun nom ou fait qui ne figure pas dans le texte fourni."
)

# Lowercased substrings that unambiguously mark a model reply as an
# error/refusal instead of a real summary (e.g. "[ERROR]", "je suis désolé,
# je ne peux pas...", "failed to generate").  Deliberately narrow: common
# French words like "exception", "impossible de" or "une erreur s'est
# produite" also appear in legitimate book summaries, and a false positive
# would fail a book for no reason.  The "je suis un modèle de langage ..."
# variants cover the model answering "who are you?" instead of summarizing
# the book (observed in real runs): a book summary never describes the LLM
# itself, and the corrective note re-asks for a grounded summary.
ERROR_MARKERS = (
    "[error]",
    "error:",
    "je suis désolé",
    "je suis desole",
    "je ne peux",
    "je n'ai pas pu",
    "je ne saurais",
    "failed to",
    "internal server error",
    "je suis un modèle de langage",
    "je suis une intelligence artificielle",
    "je suis une ia",
    "je suis un assistant",
    "je suis un programme",
    "je suis un chatbot",
    "en tant que modèle de langage",
    "en tant qu'intelligence artificielle",
    "en tant qu'ia",
)


def contains_error(raw):
    """Return True if the model reply looks like an error rather than a summary."""
    low = raw.lower()
    return any(marker in low for marker in ERROR_MARKERS)


def preprocess_text(text):
    """Clean raw book text before sending it to the model.

    Strips leading whitespace from each line, collapses runs of blank
    lines into a single paragraph separator, and drops leading/trailing
    blank lines.  Paragraph boundaries are preserved so chunk_text can
    still split oversized books on paragraph breaks.
    """
    lines, blank = [], False
    for line in text.splitlines():
        if line.strip():
            lines.append(line.lstrip())
            blank = False
        elif lines and not blank:  # one blank line separates paragraphs
            lines.append("")
            blank = True
    while lines and not lines[-1].strip():  # drop trailing blank line(s)
        lines.pop()
    return "\n".join(lines)


def build_user_message(text):
    return (
        "TEXTE DU LIVRE DÉBUT\n"
        f"{text}\n"
        "TEXTE DU LIVRE FIN\n\n"
        "Résumez maintenant ce livre en français."
    )


def _ollama_base_url():
    """Return the ollama HTTP endpoint, honoring OLLAMA_HOST like the client."""
    return os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")


def raw_chat(client, model, system_prompt, user_content, context, timeout,
             temperature=RETRY_TEMPERATURE_START):
    """Call /api/chat directly with cache_prompt=false.

    Ollama's automatic prompt cache saves the full KV state of every request
    (GBs for 40k-token chunks) and evicts older entries, causing CPU/memory
    churn between chunks.  Since our chunks share almost no prompt prefix, the
    cache is pure overhead here, so this path disables it.
    """
    base = _ollama_base_url().rstrip("/")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "cache_prompt": False,
        "options": {"temperature": temperature, "num_ctx": context,
                    "num_predict": MAX_OUTPUT_TOKENS},
    }
    resp = httpx.post(base + "/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def chat_text(client, model, user_content, context, label, system_prompt=SYSTEM_PROMPT,
              temperature=RETRY_TEMPERATURE_START):
    """One chat call: system = task instructions, user = content.

    Returns the raw reply text.  Runs the request in a daemon thread so the
    main thread can abort (raise StopRequested) as soon as ESC is pressed,
    even while a call is in flight.
    """
    t0 = time.monotonic()
    if VERBOSE:
        print(f"     {label}: calling model ...", file=sys.stderr)

    result = {}

    def _call():
        try:
            if NO_PROMPT_CACHE:
                result["raw"] = raw_chat(client, model, system_prompt,
                                         user_content, context, CALL_TIMEOUT,
                                         temperature=temperature)
            else:
                response = client.chat(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                    options={"temperature": temperature, "num_ctx": context,
                             "num_predict": MAX_OUTPUT_TOKENS},
                )
                result["raw"] = response.message.content
        except BaseException as exc:
            result["exc"] = exc

    worker = threading.Thread(target=_call, daemon=True)
    worker.start()
    while worker.is_alive():
        raise_if_stop()          # ESC pressed: abort immediately
        worker.join(timeout=0.1)
    if "exc" in result:
        raise result["exc"]

    raw = result["raw"]
    elapsed = time.monotonic() - t0
    if VERBOSE:
        print(f"     {label}: reply in {elapsed:.1f}s ({len(raw):,} chars)", file=sys.stderr)
        print(f"     {label}: reply head: {raw[:300]!r}", file=sys.stderr)
    if not raw.strip():
        raise ValueError("empty reply")
    return raw


CORRECTIVE_NOTE = (
    " Votre réponse précédente était vide ou trop courte. Rédigez un résumé détaillé "
    f"d'environ {SUMMARY_WORDS} mots (au moins 450) en français, puis terminez par une note "
    "de 1 à 10 sur une ligne séparée, par exemple : « Note : 8/10 ». N'utilisez pas de JSON, "
    "ne mentionnez aucun nom ou fait absent du texte fourni."
)


def _run_retries(client, model, user, context, label, system_prompt,
                 corrective_note, validator, keep_best=False, floor=None):
    """Call the model up to MAX_ATTEMPTS times; re-asks vary prompt and sampling.

    Retry strategy: the first retry (attempt 2) re-asks the IDENTICAL original
    prompt - a true rollback, the model sees no trace of the failure, which
    avoids the apology/refusal spiral (an observed failure mode).  From the
    third call onward a corrective note is appended to guide the model.  The
    prompt is always rebuilt from the original, so it never grows.  Sampling
    temperature rises with each attempt (RETRY_TEMPERATURE_START up to
    RETRY_TEMPERATURE_MAX) so the re-asks actually differ.

    `validator(raw)` must return None to accept the reply, ("short", reason)
    for a too-short reply, or ("error", reason) for an error-looking reply
    (never eligible for the fallback).  When `keep_best` is set and every
    attempt is too short, the longest reply is returned with a warning
    instead of raising, so the book still completes - but only if it has at
    least `floor` words when a floor is given (all callers pass
    VALIDATE_MIN_WORDS): anything shorter would be pruned by --validate, so
    it raises instead and the book is not stored.
    """
    last_exc = None
    best, best_words = "", 0
    base_user = user
    for attempt in range(MAX_ATTEMPTS):
        raise_if_stop()
        temperature = min(RETRY_TEMPERATURE_START + RETRY_TEMPERATURE_STEP * attempt,
                          RETRY_TEMPERATURE_MAX)
        try:
            raw = chat_text(client, model, user, context, f"{label} {attempt + 1}",
                            system_prompt=system_prompt, temperature=temperature)
            verdict = validator(raw)
            if verdict is None:
                return raw
            status, reason = verdict
            if keep_best and status == "short":
                words = len(raw.split())
                if words > best_words:
                    best, best_words = raw, words
            raise ValueError(reason)
        except Exception as exc:
            last_exc = exc
            print(f"  ! retrying {label} after bad reply: {str(exc)[:120]}", file=sys.stderr)
            # First retry = rollback (identical prompt); corrective note only
            # from the third call onward.  Always rebuilt from the original
            # prompt, so the retries never grow the prompt past --num-ctx.
            user = base_user + (corrective_note if attempt >= 1 else "")
    if keep_best and best:
        if floor is not None and best_words < floor:
            print(f"  ! all {label} attempts too short; best is only {best_words} words "
                  f"(below the {floor}-word minimum) -> not storing this reply",
                  file=sys.stderr)
            raise ValueError(f"best {label} reply too short ({best_words} words < "
                             f"{floor}-word minimum)")
        print(f"  ! all {label} attempts too short; using the longest one "
              f"({best_words} words)", file=sys.stderr)
        return best
    raise last_exc


def _validate_summary(raw, ground_text=None):
    if contains_error(raw):
        report_bad_reply("summary", raw, "looks like an error")
        return ("error", "summary looks like an error")
    if _tail_repeats(raw):
        report_bad_reply("summary", raw, "repeats the same text over and over")
        return ("error", "summary loops: same text repeated over and over")
    if ground_text is not None:
        absent = _grounding_absent_words(raw, ground_text)
        if len(absent) >= GROUND_ABSENT_MIN:
            report_bad_reply("summary", raw,
                             f"mentions words absent from the book: {', '.join(absent[:6])}"
                             f"{'...' if len(absent) > 6 else ''}")
            return ("error", f"summary not grounded in the book text "
                             f"({len(absent)} absent capitalized words)")
    return None


def summarize_book(client, model, text, context):
    """Summarize one book, retrying bad replies (up to MAX_ATTEMPTS attempts per call).

    Replies that look like an error (see contains_error) or that mention
    several capitalized words absent from the book text (hallucination about
    a different book) are treated as failures and retried.  A too-short reply
    is handled upstream by expand_summary, so it is not checked here.
    """
    user = build_user_message(text)
    validator = lambda raw: _validate_summary(raw, text)
    return _run_retries(client, model, user, context, "attempt", SYSTEM_PROMPT,
                        CORRECTIVE_NOTE, validator)


def _validate_expand(raw, ground_text=None):
    if contains_error(raw):
        report_bad_reply("expansion", raw, "looks like an error")
        return ("error", "expanded summary looks like an error")
    words = len(raw.split())
    if words < MIN_SUMMARY_WORDS:
        report_bad_reply("expansion", raw, f"only {words} words")
        return ("short", f"expanded summary too short ({words} words)")
    if _tail_repeats(raw):
        report_bad_reply("expansion", raw, "repeats the same text over and over")
        return ("error", "expanded summary loops: same text repeated over and over")
    if ground_text is not None:
        absent = _grounding_absent_words(raw, ground_text)
        if len(absent) >= GROUND_ABSENT_MIN:
            report_bad_reply("expansion", raw,
                             f"mentions words absent from the book: {', '.join(absent[:6])}"
                             f"{'...' if len(absent) > 6 else ''}")
            return ("error", f"expanded summary not grounded in the book text "
                             f"({len(absent)} absent capitalized words)")
    return None


def expand_summary(client, model, source, summary, context, ground_text=None):
    """Ask for a longer summary when the first one is well under 500 words.

    `source` is the full book text (single-shot) or the joined chunk
    summaries (chunked book); `ground_text` is the full book text used to
    reject hallucinations.  Replies that are shorter than MIN_SUMMARY_WORDS
    words, that look like an error (see contains_error), or that mention
    several capitalized words absent from the book text are treated as
    failures and retried.  If every attempt is still too short, the longest
    one is returned with a warning instead of failing the book, as long as it
    reaches VALIDATE_MIN_WORDS words; below that it raises so the book is
    not stored.  Error-looking replies always raise.
    """
    user = (
        "Voici à nouveau le contenu du livre.\nCONTENU DU LIVRE DÉBUT\n"
        f"{source}\nCONTENU DU LIVRE FIN\n\n"
        f"Le résumé précédent ne faisait que {len(summary.split())} mots, mais il doit faire "
        f"au moins {MERGE_MIN_WORDS} mots, idéalement environ {SUMMARY_WORDS}. Réécrivez-le en un "
        "résumé beaucoup plus détaillé de CE livre, en français, et terminez par la note de 1 à 10 "
        "sur une ligne séparée (par exemple : « Note : 8/10 »)."
    )
    validator = (lambda raw: _validate_expand(raw, ground_text)) if ground_text else _validate_expand
    return _run_retries(client, model, user, context, "expansion", SYSTEM_PROMPT,
                        CORRECTIVE_NOTE, validator, keep_best=True,
                        floor=VALIDATE_MIN_WORDS)


def chunk_text(text, chunk_chars):
    """Split text into chunks of roughly equal size, at most chunk_chars chars.

    Paragraphs are grouped so every chunk gets about the same share of the
    text (total chars / number of chunks) instead of the first chunks being
    full and the last one tiny.  Paragraph boundaries are preserved; a single
    paragraph larger than chunk_chars is hard-cut.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n")) if p.strip()]
    if not paragraphs:
        return []

    # Paragraphs alone too big for one chunk are hard-cut into pieces.
    pieces = []
    for p in paragraphs:
        if len(p) > chunk_chars:
            pieces.extend(p[i : i + chunk_chars] for i in range(0, len(p), chunk_chars))
        else:
            pieces.append(p)
    paragraphs = pieces

    sep = 2  # "\n\n" between paragraphs
    total = sum(len(p) for p in paragraphs) + sep * (len(paragraphs) - 1)
    n_chunks = max(1, math.ceil(total / chunk_chars))
    target = total / n_chunks

    # Cumulative char counts (separators included) up to each paragraph.
    cum, acc = [], 0
    for i, p in enumerate(paragraphs):
        acc += len(p) + (sep if i else 0)
        cum.append(acc)

    # For each fair share k*target, split at the paragraph whose cumulative
    # size is closest to it.  Duplicate boundaries (one paragraph spanning
    # more than a share) simply merge two chunks.
    bounds = set()
    for k in range(1, n_chunks):
        pos = bisect.bisect_left(cum, k * target)
        candidates = [i for i in (pos - 1, pos) if 0 <= i < len(cum)]
        bounds.add(min(candidates, key=lambda i: abs(cum[i] - k * target)) + 1)

    chunks, start = [], 0
    for boundary in sorted(bounds) + [len(paragraphs)]:
        if boundary > start:
            chunks.append("\n\n".join(paragraphs[start:boundary]))
        start = boundary

    # A boundary chunk can still exceed the cap when a paragraph near a split
    # point is large; re-split those with a plain cap-only greedy pass.
    fixed = []
    for chunk in chunks:
        if len(chunk) <= chunk_chars:
            fixed.append(chunk)
            continue
        cur, cur_len = [], 0
        for p in chunk.split("\n\n"):
            add = len(p) + (sep if cur else 0)
            if cur and cur_len + add > chunk_chars:
                fixed.append("\n\n".join(cur))
                cur, cur_len = [], 0
                add = len(p)
            cur.append(p)
            cur_len += add
        if cur:
            fixed.append("\n\n".join(cur))
    return fixed


def first_chunk(text, chunk_chars):
    """Return the start of the text, at most chunk_chars chars long.

    Cuts at the last paragraph break within the limit so the model does not
    receive a sentence cut in half; falls back to a hard cut when there is
    no paragraph break nearby.  Used by fast mode.
    """
    if len(text) <= chunk_chars:
        return text
    cut = text.rfind("\n\n", 0, chunk_chars)
    if cut > 0:
        return text[:cut]
    return text[:chunk_chars]


def build_chunk_message(chunk_text):
    return (
        "PASSAGE DU LIVRE DÉBUT\n"
        f"{chunk_text}\n"
        "PASSAGE DU LIVRE FIN\n\n"
        f"Résumez ce passage en français ({CHUNK_WORDS_MIN} à {CHUNK_WORDS_MAX} mots)."
    )


def _validate_chunk(raw, ground_text=None):
    words = len(raw.split())
    if words < MIN_CHUNK_WORDS:
        report_bad_reply("chunk", raw, f"only {words} words")
        return ("error", f"chunk summary too short ({words} words)")
    if _tail_repeats(raw):
        report_bad_reply("chunk", raw, "repeats the same text over and over")
        return ("error", "chunk summary loops: same text repeated over and over")
    if ground_text is not None:
        absent = _grounding_absent_words(raw, ground_text)
        if len(absent) >= GROUND_ABSENT_MIN:
            report_bad_reply("chunk", raw,
                             f"mentions words absent from the book: {', '.join(absent[:6])}"
                             f"{'...' if len(absent) > 6 else ''}")
            return ("error", f"chunk summary not grounded in the book text "
                             f"({len(absent)} absent capitalized words)")
    return None


def summarize_chunk(client, model, chunk, context, ground_text=None):
    """Summarize one chunk (300-400 French words), retrying bad replies
    (up to MAX_ATTEMPTS attempts per call).

    Replies shorter than MIN_CHUNK_WORDS words are treated as failures and
    retried, so a degenerate reply (e.g. "#") cannot pollute the merge; when
    `ground_text` (the full book text) is given, replies that mention several
    capitalized words absent from the book are also retried (hallucination).
    """
    user = build_chunk_message(chunk)
    validator = (lambda raw: _validate_chunk(raw, ground_text)) if ground_text else _validate_chunk
    return _run_retries(client, model, user, context, "essai", CHUNK_SYSTEM_PROMPT,
                        CHUNK_CORRECTIVE_NOTE, validator)


def _validate_merge(raw, ground_text=None):
    if contains_error(raw):
        report_bad_reply("merge", raw, "looks like an error")
        return ("error", "merge summary looks like an error")
    words = len(raw.split())
    if words < MIN_SUMMARY_WORDS:
        report_bad_reply("merge", raw, f"only {words} words")
        return ("short", f"merge summary too short ({words} words)")
    if _tail_repeats(raw):
        report_bad_reply("merge", raw, "repeats the same text over and over")
        return ("error", "merge summary loops: same text repeated over and over")
    if ground_text is not None:
        absent = _grounding_absent_words(raw, ground_text)
        if len(absent) >= GROUND_ABSENT_MIN:
            report_bad_reply("merge", raw,
                             f"mentions words absent from the book: {', '.join(absent[:6])}"
                             f"{'...' if len(absent) > 6 else ''}")
            return ("error", f"merge summary not grounded in the book text "
                             f"({len(absent)} absent capitalized words)")
    return None


def merge_summaries(client, model, summaries, context, ground_text=None):
    """Merge per-chunk summaries into the final book summary, retrying bad
    replies (up to MAX_ATTEMPTS attempts per call).

    Replies that are shorter than MIN_SUMMARY_WORDS words, that look like an
    error (see contains_error), or that (when `ground_text`, the full book
    text, is given) mention several capitalized words absent from the book
    are treated as failures and retried.  If every attempt is still too
    short, the longest one is returned with a warning instead of failing the
    book (main() then gives expand_summary one more chance), as long as it
    reaches VALIDATE_MIN_WORDS words; below that it raises so the book is
    not stored.  Error-looking replies always raise.
    """
    body = "\n\n".join(f"- {s}" for s in summaries)
    user = (
        "RÉSUMÉS DES PASSAGES DU LIVRE\n"
        f"{body}\n\n"
        f"Ce livre a été découpé en {len(summaries)} passages, résumés ci-dessus. Rédigez "
        f"maintenant le résumé final du livre ENTIER en français : au moins {MERGE_MIN_WORDS} "
        f"mots, idéalement environ {SUMMARY_WORDS}. Le résumé doit couvrir TOUS les passages et "
        "comporter plusieurs paragraphes. Terminez par une note de 1 à 10 sur une ligne séparée "
        "(par exemple : « Note : 8/10 »)."
    )
    validator = (lambda raw: _validate_merge(raw, ground_text)) if ground_text else _validate_merge
    return _run_retries(client, model, user, context, "merge", MERGE_SYSTEM_PROMPT,
                        MERGE_CORRECTIVE_NOTE, validator, keep_best=True,
                        floor=VALIDATE_MIN_WORDS)


def _tail_repeats(raw):
    """Return True when the model is stuck looping the same text over and over.

    Extracts the last FAST_REPEAT_TAIL_CHARS chars of the reply (after
    trailing whitespace); if that fragment appears more than
    FAST_REPEAT_MAX_COUNT times in the whole reply, the model is repeating
    itself instead of summarizing, so the reply is treated as an error.
    """
    tail = raw.rstrip()[-FAST_REPEAT_TAIL_CHARS:]
    if not tail.strip():
        return False
    return raw.count(tail) > FAST_REPEAT_MAX_COUNT


def _grounding_absent_words(reply, text):
    """Return capitalized words of `reply` absent from `text` (hallucination evidence).

    A word counts only when it is capitalized mid-sentence (positional
    capitals at the start of a sentence are ignored), is distinctive (not in
    _GROUND_STOP, at least 4 letters), and has no occurrence in the book text
    (case- and diacritic-insensitive, substring match so plurals and
    inflected forms still hit).
    """
    low_text = unicodedata.normalize("NFD", text.lower())
    low_text = "".join(c for c in low_text if not unicodedata.combining(c))
    absent = set()
    for m in re.finditer(r"[A-Za-zÀ-ÖØ-öø-ÿ'’\-]+", reply):
        word = m.group()
        low = unicodedata.normalize("NFD", word.lower())
        low = "".join(c for c in low if not unicodedata.combining(c)).strip("'-’")
        if len(low) < 4 or low in _GROUND_STOP:
            continue
        if not word[0].isupper():
            continue
        before = reply[:m.start()].rstrip()
        if not before or before[-1] in ".!?…:":
            continue  # positional capital at the start of a sentence
        if low_text.count(low) == 0:
            absent.add(low)
    return sorted(absent)


def _validate_fast(raw, ground_text=None):
    if contains_error(raw):
        report_bad_reply("fast", raw, "looks like an error")
        return ("error", "fast summary looks like an error")
    if not raw.strip():
        report_bad_reply("fast", raw, "empty reply")
        return ("error", "fast summary is empty")
    words = len(raw.split())
    if words < FAST_MIN_WORDS:
        report_bad_reply("fast", raw, f"only {words} words (min {FAST_MIN_WORDS})")
        return ("short", f"fast summary too short ({words} words)")
    empty_lines = sum(1 for line in raw.splitlines() if not line.strip())
    if empty_lines >= FAST_MAX_EMPTY_LINES:
        report_bad_reply("fast", raw,
                         f"{empty_lines} empty lines: looks like the book text echoed back")
        return ("error", f"fast summary repeats the book text ({empty_lines} empty lines)")
    if _tail_repeats(raw):
        report_bad_reply("fast", raw, "repeats the same text over and over")
        return ("error", "fast summary loops: same text repeated over and over")
    if ground_text is not None:
        absent = _grounding_absent_words(raw, ground_text)
        if len(absent) >= GROUND_ABSENT_MIN:
            report_bad_reply("fast", raw,
                             f"mentions words absent from the book: {', '.join(absent[:6])}"
                             f"{'...' if len(absent) > 6 else ''}")
            return ("error", f"fast summary not grounded in the book text "
                             f"({len(absent)} absent capitalized words)")
    return None


def summarize_fast(client, model, text, context, ground_text=None):
    """Summarize a book in fast mode: one single call on the start of the book.

    The reply must be at least FAST_MIN_WORDS words and a single paragraph,
    with no score line; it is checked for error-looking content, emptiness,
    insufficient length, signs that the book text was echoed back (too many
    blank lines), signs that the model is stuck repeating itself, and (when
    `ground_text` is given, the full book text) signs that the reply is a
    hallucination about a different book: several capitalized words with no
    occurrence in the book text.  Bad replies are retried up to
    MAX_ATTEMPTS attempts; if every attempt is too short, the longest one is
    kept with a warning instead of failing the book, as long as it reaches
    VALIDATE_MIN_WORDS words (the floor --validate enforces); below that it
    raises so the book is not stored.
    """
    user = (
        "DÉBUT DU LIVRE\n"
        f"{text}\n"
        "FIN DU DÉBUT DU LIVRE\n\n"
        "Résumez ce livre en français."
    )
    validator = (lambda raw: _validate_fast(raw, ground_text)) if ground_text else _validate_fast
    return _run_retries(client, model, user, context, "essai", FAST_SYSTEM_PROMPT,
                        FAST_CORRECTIVE_NOTE, validator, keep_best=True,
                        floor=VALIDATE_MIN_WORDS)


BAD_REPLY_HEAD = 300           # chars of a rejected reply shown by default (full in --verbose)


def report_bad_reply(label, raw, reason):
    """Print a rejected LLM reply so the user can see why a retry happened.

    Only the first BAD_REPLY_HEAD chars are shown by default: a rejected
    "too short" reply is usually a near-complete summary, and printing it in
    full makes the book's content appear twice on screen.  Use --verbose for
    the full text.
    """
    print(f"  ! {label}: bad reply ({reason}):", file=sys.stderr)
    if VERBOSE:
        print(raw, file=sys.stderr)
    else:
        head = raw if len(raw) <= BAD_REPLY_HEAD else raw[:BAD_REPLY_HEAD] + " ..."
        print(head, file=sys.stderr)
    print(file=sys.stderr)


def print_llm_output(label, text):
    """Show one raw LLM output in full on screen (e.g. a passage summary)."""
    print(f"----- {label} -----")
    print(text)
    print(flush=True)


def print_result(path, raw):
    """Print one result on screen, with a trailing blank line."""
    line = "=" * 72
    print(line)
    print(f"File:   {path}")
    print(f"Summary: {raw}")
    print(line)
    print(flush=True)


OUTPUT_HEADER = ("file path", "llm output")


def _load_rows(output_path):
    """Return (header, rows) read from the .xlsx output file.

    `header` is the actual first row (falling back to OUTPUT_HEADER when the
    file is missing), and `rows` is the list of data rows with ALL their
    columns preserved (e.g. a "review" column added by review_summaries.py).
    Skips the header row and empty rows; empty cells come back as "".  Kept
    as a list (not deduplicated) so --validate can still report duplicate
    book entries.
    """
    header = list(OUTPUT_HEADER)
    rows = []
    if not output_path.exists():
        return header, rows
    wb = openpyxl.load_workbook(output_path, read_only=True, data_only=True)
    try:
        for i, row in enumerate(wb.active.iter_rows(values_only=True)):
            if i == 0:
                if row:
                    header = ["" if c is None else str(c) for c in row]
                continue
            if not row or row[0] in (None, ""):
                continue  # empty rows
            rows.append(["" if c is None else str(c) for c in row])
    finally:
        wb.close()
    return header, rows


def _save_rows(output_path, rows, header=None):
    """Write the header and every row to the .xlsx output file.

    Every column of each row is preserved (rows are padded with empty cells
    to the header width), so a "review" column added by review_summaries.py
    survives any rewrite.  The save is atomic: the workbook is written to a
    temp file next to the output, then moved over it, so a crash mid-save
    never corrupts the previous file (a full rewrite is required because
    xlsx cannot append).
    """
    if header is None:
        header = list(OUTPUT_HEADER)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(list(header))
    for row in rows:
        cells = list(row)
        if len(cells) < len(header):
            cells += [""] * (len(header) - len(cells))
        ws.append(cells)
    tmp = output_path.with_name(output_path.name + ".tmp")
    wb.save(tmp)
    os.replace(tmp, output_path)


def already_done(output_path):
    """Return paths already successfully processed, from an existing output file.

    Books whose row has an empty "llm output" or one starting with "[ERROR]"
    are treated as failures and are NOT skipped, so they get retried.
    """
    done = set()
    _, rows = _load_rows(output_path)
    for row in rows:
        if len(row) > 1 and row[1].strip() and not row[1].lstrip().startswith("[ERROR]"):
            done.add(row[0])
    return done


def _split_mode_note(raw):
    """Return (mode_note, reply): split off the leading '[FAST: ...]' /
    '[CHUNKED: ...]' line the script prepends to stored replies.
    """
    first, _, rest = raw.partition("\n")
    if first.startswith("[") and first.endswith("]") and rest:
        return first, rest
    return "", raw


def validate_output(output):
    """Validate every row of the output spreadsheet against its book file and prune bad rows.

    Duplicate book entries (the same file path more than once) are detected
    first and removed, keeping only the LAST row per path (the dict in main()
    deduplicates the same way).  Then a row is removed (pruned) when its book
    file exists and the reply:
      - starts with "[ERROR]", looks like an error/refusal, or is empty;
      - is shorter than VALIDATE_MIN_WORDS words;
      - is a fast-mode reply with too many empty lines (book text echoed back);
      - loops on the same text (see _tail_repeats);
      - mentions several capitalized words absent from the book text
        (hallucination about a different book, see _grounding_absent_words).

    Rows whose book file is missing are kept (they cannot be judged).  Prints
    the full list of duplicates and pruned rows and rewrites the file (header +
    kept rows).  Does NOT call the model.
    """
    header, raw_rows = _load_rows(output)
    if not raw_rows:
        print(f"nothing to validate in {output}", file=sys.stderr)
        return
    print(f"validating {len(raw_rows)} rows in {output} ...", file=sys.stderr)

    # Detect duplicate book entries (same path more than once): keep the LAST
    # row per path, list the earlier ones as duplicates.
    last_idx, counts = {}, {}
    for i, row in enumerate(raw_rows):
        last_idx[row[0]] = i
        counts[row[0]] = counts.get(row[0], 0) + 1
    rows, duplicates = [], []
    for i, row in enumerate(raw_rows):
        if i == last_idx[row[0]]:
            rows.append(row)
        else:
            duplicates.append((row[0], counts[row[0]]))

    kept, pruned = {}, []
    for row in rows:
        path, raw = row[0], row[1]
        try:
            text = preprocess_text(Path(path).read_text(encoding="utf-8", errors="replace"))
        except OSError:
            kept[path] = row  # file missing: cannot judge, keep
            continue
        note, content = _split_mode_note(raw)
        reasons = []
        if raw.lstrip().startswith("[ERROR]") or contains_error(raw) or not raw.strip():
            reasons.append("error/refusal/empty reply")
        words = len(content.split())
        if words < VALIDATE_MIN_WORDS:
            reasons.append(f"too short ({words} words)")
        if note.startswith("[FAST:") and \
                sum(1 for line in content.splitlines() if not line.strip()) >= FAST_MAX_EMPTY_LINES:
            reasons.append("book text echoed back (empty lines)")
        if content.strip() and _tail_repeats(content):
            reasons.append("loops on the same text")
        absent = _grounding_absent_words(content, text)
        if len(absent) >= GROUND_ABSENT_MIN:
            reasons.append("hallucination: words absent from the book: "
                           + ", ".join(absent[:8]) + ("..." if len(absent) > 8 else ""))
        if reasons:
            pruned.append((path, reasons, raw))
        else:
            kept[path] = row

    _save_rows(output, list(kept.values()), header)

    print(f"validated {len(raw_rows)} rows: {len(duplicates)} duplicate(s) removed, "
          f"{len(pruned)} bad row(s) pruned, {len(kept)} kept "
          f"-> remaining rows written back to {output}", file=sys.stderr)
    for path, n in duplicates:
        print(f"  - {path}", file=sys.stderr)
        print(f"      duplicate entry: same path appears {n} times; the last row was kept",
              file=sys.stderr)
    for path, reasons, raw in pruned:
        head = " ".join(raw.split())
        if len(head) > 90:
            head = head[:90] + " ..."
        print(f"  - {path}", file=sys.stderr)
        print(f"      {', '.join(reasons)}", file=sys.stderr)
        print(f"      {head}", file=sys.stderr)


def main():
    global VERBOSE, NO_PROMPT_CACHE, CALL_TIMEOUT, MAX_ATTEMPTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="folder containing the books (.txt, scanned recursively)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"ollama model (default: {DEFAULT_MODEL})")
    parser.add_argument("--output", default="book_reviews.xlsx",
                        help="output spreadsheet (.xlsx) path (default: book_reviews.xlsx)")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX,
                        help=f"context window in tokens (default: {DEFAULT_NUM_CTX}; "
                             "use 0 to auto-detect from the model)")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                        help=f"max tokens per passage when a book is chunked, or per "
                             f"fast-mode call (default: {DEFAULT_CHUNK_SIZE}; must stay "
                             "below --num-ctx)")
    parser.add_argument("--fast", action="store_true",
                        help="fast mode: one single call per book on the start of the "
                             "book (the first ~--chunk-size tokens), summary of at least "
                             "100 words, no upper limit, no score line")
    parser.add_argument("-n", "--limit", type=int, default=0,
                        help="process at most N books not yet in the output file, "
                             "in sorted order, taking the LAST N (0 = all)")
    parser.add_argument("--verbose", action="store_true",
                        help="print extra detail: per-call timing, token counts, raw replies")
    parser.add_argument("--no-prompt-cache", action="store_true",
                        help="disable ollama's prompt cache (avoids CPU churn from KV "
                             "state saves between chunks)")
    parser.add_argument("--timeout", type=int, default=600,
                        help="per-call timeout in seconds (default: 600)")
    parser.add_argument("--retries", type=int, default=MAX_ATTEMPTS,
                        help=f"maximum number of attempts per model call, including "
                             f"the first (default: {MAX_ATTEMPTS})")
    parser.add_argument("--validate", action="store_true",
                        help="validate every row of the output spreadsheet against its "
                             "book file and prune (remove) bad rows: duplicate entries "
                             "for the same book, [ERROR] rows, empty or too-short "
                             "replies, echoed book text, looping replies, and "
                             "hallucinations (names absent from the book). Prints the "
                             "pruned list and rewrites the file. Does not call the model.")
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be >= 0")
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be > 0")
    if args.num_ctx < 0:
        parser.error("--num-ctx must be >= 0 (0 = auto-detect)")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")
    if args.retries < 1:
        parser.error("--retries must be >= 1")

    if args.validate:
        validate_output(Path(args.output))
        return

    VERBOSE = args.verbose
    NO_PROMPT_CACHE = args.no_prompt_cache
    CALL_TIMEOUT = args.timeout
    MAX_ATTEMPTS = args.retries

    start_esc_watcher()

    folder = Path(args.folder)
    if not folder.is_dir():
        parser.error(f"folder not found: {folder}")

    files = sorted(p for p in folder.rglob("*.txt") if p.is_file())
    if not files:
        print(f"no .txt books found under {folder}", file=sys.stderr)
        sys.exit(1)

    output = Path(args.output)
    # Parse the output file if it already exists, so books processed in
    # earlier runs are dropped BEFORE --limit is applied (previously-failed
    # books are retried).  Otherwise -n N would re-pick the already-processed
    # books and skip them all, instead of analyzing the next N unprocessed
    # ones.
    resume_set = already_done(output)
    total_found = len(files)
    already_processed = len(resume_set)
    print(f"total books found: {total_found}", file=sys.stderr)
    print(f"already processed (in {output}): {already_processed}", file=sys.stderr)
    if resume_set:
        kept = [p for p in files if str(p) not in resume_set]
        if len(kept) != len(files):
            print(f"skipping {len(files) - len(kept)} file(s) already processed "
                  f"(found in {output})", file=sys.stderr)
        files = kept
    if args.limit:
        files = files[-args.limit:]
    if not files:
        print(f"all books under {folder} already processed (see {output})",
              file=sys.stderr)
        sys.exit(0)
    print(f"books to process this run: {len(files)}", file=sys.stderr)

    client = ollama.Client(timeout=args.timeout)
    try:
        client.list()  # fails fast if the server is down or unreachable
    except Exception as exc:
        print(f"  !! cannot reach ollama at {_ollama_base_url()}: {exc}",
              file=sys.stderr)
        sys.exit(1)
    context = detect_context_length(client, args.model, args.num_ctx)
    max_book_tokens = context - ANSWER_TOKEN_RESERVE
    print(f"model {args.model}: context window {context} tokens "
          f"(up to {max_book_tokens:,} tokens of book text per call)", file=sys.stderr)

    # In-memory rows (path -> [path, llm_output, ...]); last row per path
    # wins, so a book that failed then succeeded never keeps a stale [ERROR]
    # row.  Extra columns (e.g. a "review" column) are preserved.  The whole
    # workbook is saved after every book (xlsx cannot append in place), which
    # keeps the file crash-safe just like the old per-book CSV flush.
    header, loaded = _load_rows(output)
    rows = {row[0]: row for row in loaded}

    processed = failed = 0
    stopped_by_user = False
    try:
        for i, path in enumerate(files, 1):
            raise_if_stop()
            print(f"[{i}/{len(files)}] {path}", file=sys.stderr)
            book_t0 = time.monotonic()
            llm_output = ""
            failed_book = False
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                raw_len = len(text)
                text = preprocess_text(text)
                if args.fast:
                    # Fast mode: ONE call on the start of the book, no word-count
                    # requirement, no score line, no chunk/merge pipeline.
                    chunk_chars = int(min(args.chunk_size, max_book_tokens) * CHARS_PER_TOKEN)
                    fast_input = first_chunk(text, chunk_chars)
                    est_tokens = len(fast_input) / CHARS_PER_TOKEN
                    if VERBOSE:
                        print(f"     {raw_len:,} chars read -> {len(text):,} chars after "
                              f"preprocessing; fast mode sends the first {len(fast_input):,} "
                              f"chars (~{int(est_tokens):,} tokens)", file=sys.stderr)
                    raw = summarize_fast(client, args.model, fast_input, context,
                                         ground_text=text)
                    mode_note = "[FAST: first chunk only]\n"
                else:
                    est_tokens = len(text) / CHARS_PER_TOKEN
                    if VERBOSE:
                        print(f"     {raw_len:,} chars read -> {len(text):,} chars "
                              f"after preprocessing (empty lines and leading spaces removed), "
                              f"~{int(est_tokens):,} tokens estimated", file=sys.stderr)
                    if est_tokens <= max_book_tokens:
                        # Whole book fits in the context window: single shot.
                        raw = summarize_book(client, args.model, text, context)
                        source_for_expand = text
                        mode_note = ""
                    else:
                        # Book too big: feed it in chunks, then merge the summaries.
                        chunk_chars = int(min(args.chunk_size, max_book_tokens) * CHARS_PER_TOKEN)
                        chunks = chunk_text(text, chunk_chars)
                        print(f"     book too big (~{int(est_tokens):,} tokens) -> "
                              f"{len(chunks)} passages", file=sys.stderr)
                        summaries = []
                        for k, chunk in enumerate(chunks, 1):
                            raise_if_stop()
                            print(f"     passage {k}/{len(chunks)}", file=sys.stderr)
                            chunk_summary = summarize_chunk(client, args.model, chunk, context,
                                                            ground_text=text)
                            print_llm_output(f"passage {k}/{len(chunks)} summary", chunk_summary)
                            summaries.append(chunk_summary)
                            if VERBOSE:
                                print(f"        -> {len(chunk_summary.split())} words",
                                      file=sys.stderr)
                        raw = merge_summaries(client, args.model, summaries, context,
                                              ground_text=text)
                        source_for_expand = "\n\n".join(summaries)
                        mode_note = f"[CHUNKED: {len(chunks)} passages]\n"
                    if len(raw.split()) < MIN_SUMMARY_WORDS:
                        print(f"     summary only {len(raw.split())} words -> asking for a longer one",
                              file=sys.stderr)
                        raw = expand_summary(client, args.model, source_for_expand, raw, context,
                                             ground_text=text)
                        print(f"     now {len(raw.split())} words", file=sys.stderr)
                if VERBOSE:
                    print(f"     book done in {time.monotonic() - book_t0:.1f}s", file=sys.stderr)
                llm_output = raw
                print_result(path, mode_note + raw)
            except (ValueError, OSError, httpx.HTTPError, ollama.ResponseError) as exc:
                failed += 1
                failed_book = True
                llm_output = f"[ERROR] {exc}"
                print(f"  !! failed: {exc}", file=sys.stderr)
                print_result(path, llm_output)
            except Exception as exc:
                # Unexpected bug: don't bury it in the output file as a retryable failure.
                print(f"  !! unexpected error for {path}:", file=sys.stderr)
                traceback.print_exc()
                raise
            if args.fast and failed_book:
                # Fast mode: a failed book is not recorded in the output file at
                # all, so the next run retries it instead of keeping a "[ERROR]"
                # row.
                print("  !! not writing this book to the output file (failed in fast mode)",
                      file=sys.stderr)
            else:
                rows[str(path)] = [str(path), llm_output]
                _save_rows(output, rows.values(), header)
            processed += 1
    except (StopRequested, KeyboardInterrupt):
        stopped_by_user = True
    finally:
        if rows:
            # Safety net: if the loop was interrupted mid-book, re-save so the
            # file always holds the latest completed rows (idempotent).
            _save_rows(output, rows.values(), header)

    print(f"\ndone: {processed} processed, {failed} failed "
          f"-> results in {output}", file=sys.stderr)
    if stopped_by_user:
        print("stopped by user (ESC or Ctrl-C pressed); the current book was not "
              "recorded and will be retried on the next run", file=sys.stderr)
    if failed:
        print("failed books have \"llm output\" starting with [ERROR]",
              file=sys.stderr)


if __name__ == "__main__":
    main()
