#!/usr/bin/env python3
"""Summarize books (.txt) in a folder using Ollama and write results to a CSV.

For each book the FULL text is fed to the model (mistral-nemo:12b by default).
Books that fit in the context window are summarized in one shot; bigger books
are split into passages (~--chunk-size tokens, default 45000, near the safe
limit), each summarized in 200-300 French words, then the passage summaries
are merged into the final ~500-word summary plus a 1-10 score.  The final
reply is stored in the CSV (column "llm output") and shown on screen.

Usage examples:
  python summarize_books.py "Africa"                 # all books
  python summarize_books.py "Africa" -n 5            # only 5 books
  python summarize_books.py "Africa" -n 5 --verbose  # show timing + raw replies

If the output CSV already exists, books already present in it (with a real
reply, not "[ERROR]") are skipped automatically; re-running picks up where
the previous run stopped.  Failed books are retried.

Press ESC at any time to stop (Ctrl-C also works); the current book is not
recorded and will be retried on the next run.

Each result is printed on screen AND appended to the CSV.
CSV columns: file path, llm output (the model's full plain-text reply).

The prompt sent to the model is written in French and asks for a ~500-word
summary of the book plus a score from 1 to 10, both in French.  Each passage
summary is 200-300 words.  Books too big for the context window are never
truncated: they are chunked and the chunk summaries are merged.

Context notes (16 GB VRAM): the default --num-ctx 49152 keeps the model stable
on this GPU.  Larger values (e.g. 131072) offload layers to CPU and can make
the ollama runner crash, which looks like the program being stuck.  To shrink
the KV cache so more layers fit on the GPU, restart the ollama server with
OLLAMA_KV_CACHE_TYPE=q8_0.
"""

import argparse
import csv
import re
import sys
import threading
import time
from pathlib import Path

import httpx
import ollama

DEFAULT_MODEL = "mistral-nemo:12b"
DEFAULT_NUM_CTX = 49152        # fits 16 GB VRAM with headroom (weights ~7 GB + f16 KV)
DEFAULT_CHUNK_SIZE = 45000     # ~safe limit: num_ctx(49152) - answer reserve(2500) - margin
SUMMARY_WORDS = 500
MIN_SUMMARY_WORDS = 350        # below this, ask the model for a longer summary
CHARS_PER_TOKEN = 3.5          # conservative estimate for French/English prose
ANSWER_TOKEN_RESERVE = 2500    # tokens reserved for the model's answer
VERBOSE = False                # set by --verbose
NO_PROMPT_CACHE = False        # set by --no-prompt-cache
CALL_TIMEOUT = 600             # per-call timeout (set from --timeout)
MAX_OUTPUT_TOKENS = 1200       # hard cap on reply length: stops runaway generations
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
# user asks for auto-detection (--num-ctx 0).
DEFAULT_FALLBACK_CONTEXT = 131072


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
        f"{DEFAULT_FALLBACK_CONTEXT} (native NeMo 128k; override with --num-ctx)",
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


CHUNK_WORDS_MIN, CHUNK_WORDS_MAX = 200, 300   # per-chunk summary length (French)
MIN_CHUNK_WORDS = 50                          # below this a chunk reply is retried

CHUNK_SYSTEM_PROMPT = (
    "Vous êtes un critique littéraire. On vous donne un passage d'un livre. "
    f"Rédigez un résumé de CE passage en français, de {CHUNK_WORDS_MIN} à {CHUNK_WORDS_MAX} mots. "
    "Couvrez les points essentiels du passage. N'utilisez pas de JSON. Ne citez pas le texte du livre."
)

MERGE_SYSTEM_PROMPT = (
    "Vous êtes un critique littéraire. On vous donne les résumés de tous les passages d'un livre. "
    f"Rédigez un résumé final du livre ENTIER en français, d'environ {SUMMARY_WORDS} mots "
    "(au moins 450). Terminez votre réponse par une note de 1 à 10 évaluant la qualité du livre, "
    "sur une ligne séparée, par exemple : « Note : 8/10 ». N'utilisez pas de JSON."
)

CHUNK_CORRECTIVE_NOTE = (
    " Votre réponse précédente était vide ou trop courte. Rédigez un résumé de CE passage en "
    f"français, de {CHUNK_WORDS_MIN} à {CHUNK_WORDS_MAX} mots. N'utilisez pas de JSON, ne citez "
    "pas le texte du passage."
)

MERGE_CORRECTIVE_NOTE = (
    " Votre réponse précédente était vide ou trop courte. Rédigez le résumé final du livre ENTIER "
    f"d'environ {SUMMARY_WORDS} mots (au moins 450) en français, puis terminez par une note de "
    "1 à 10 sur une ligne séparée, par exemple : « Note : 8/10 ». N'utilisez pas de JSON."
)


def build_user_message(text):
    return (
        "TEXTE DU LIVRE DÉBUT\n"
        f"{text}\n"
        "TEXTE DU LIVRE FIN\n\n"
        "Résumez maintenant ce livre en français."
    )


def raw_chat(client, model, system_prompt, user_content, context, timeout):
    """Call /api/chat directly with cache_prompt=false.

    Ollama's automatic prompt cache saves the full KV state of every request
    (GBs for 40k-token chunks) and evicts older entries, causing CPU/memory
    churn between chunks.  Since our chunks share almost no prompt prefix, the
    cache is pure overhead here, so this path disables it.
    """
    base = str(client._client.base_url).rstrip("/")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "cache_prompt": False,
        "options": {"temperature": 0.3, "num_ctx": context,
                    "num_predict": MAX_OUTPUT_TOKENS},
    }
    resp = httpx.post(base + "/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def chat_text(client, model, user_content, context, label, system_prompt=SYSTEM_PROMPT):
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
                                         user_content, context, CALL_TIMEOUT)
            else:
                response = client.chat(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                    options={"temperature": 0.3, "num_ctx": context,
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
    "de 1 à 10 sur une ligne séparée, par exemple : « Note : 8/10 ». N'utilisez pas de JSON."
)


def summarize_book(client, model, text, context):
    """Summarize one book, retrying up to twice if the reply is empty.

    Returns the raw reply text.
    """
    user = build_user_message(text)
    last_exc = None
    for attempt in range(3):
        raise_if_stop()
        try:
            return chat_text(client, model, user, context, f"attempt {attempt + 1}")
        except Exception as exc:
            last_exc = exc
            print(f"  ! retrying after bad reply: {str(exc)[:120]}", file=sys.stderr)
            user = user + CORRECTIVE_NOTE
    raise last_exc


def expand_summary(client, model, source, summary, context):
    """Ask for a longer summary when the first one is well under 500 words.

    `source` is the full book text (single-shot) or the joined chunk
    summaries (chunked book).  Returns the raw reply text.
    """
    user = (
        "Voici à nouveau le contenu du livre.\nCONTENU DU LIVRE DÉBUT\n"
        f"{source}\nCONTENU DU LIVRE FIN\n\n"
        f"Le résumé précédent ne faisait que {len(summary.split())} mots, mais il doit faire "
        f"environ {SUMMARY_WORDS} mots (au moins 450). Réécrivez-le en un résumé beaucoup plus "
        "détaillé de CE livre, en français, et terminez par la note de 1 à 10 sur une ligne "
        "séparée (par exemple : « Note : 8/10 »)."
    )
    return chat_text(client, model, user, context, "expansion")


def chunk_text(text, chunk_chars):
    """Split text into chunks of at most chunk_chars chars, on paragraph boundaries."""
    paragraphs = re.split(r"\n\s*\n", text.replace("\r\n", "\n"))
    chunks, cur, cur_len = [], [], 0
    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        if len(p) > chunk_chars:  # one paragraph alone is too big: hard-cut it
            if cur:
                chunks.append("\n\n".join(cur))
                cur, cur_len = [], 0
            for i in range(0, len(p), chunk_chars):
                chunks.append(p[i : i + chunk_chars])
            continue
        if cur and cur_len + len(p) + 2 > chunk_chars:
            chunks.append("\n\n".join(cur))
            cur, cur_len = [], 0
        cur.append(p)
        cur_len += len(p) + 2
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def build_chunk_message(chunk_text):
    return (
        "PASSAGE DU LIVRE DÉBUT\n"
        f"{chunk_text}\n"
        "PASSAGE DU LIVRE FIN\n\n"
        f"Résumez ce passage en français ({CHUNK_WORDS_MIN} à {CHUNK_WORDS_MAX} mots)."
    )


def summarize_chunk(client, model, chunk, context):
    """Summarize one chunk (200-300 French words), retrying up to twice.

    Replies shorter than MIN_CHUNK_WORDS words are treated as failures and
    retried, so a degenerate reply (e.g. "#") cannot pollute the merge.
    """
    user = build_chunk_message(chunk)
    last_exc = None
    for attempt in range(3):
        raise_if_stop()
        try:
            raw = chat_text(client, model, user, context, f"essai {attempt + 1}",
                            system_prompt=CHUNK_SYSTEM_PROMPT)
            if len(raw.split()) < MIN_CHUNK_WORDS:
                raise ValueError(f"chunk summary too short ({len(raw.split())} words)")
            return raw
        except Exception as exc:
            last_exc = exc
            print(f"  ! retrying chunk after bad reply: {str(exc)[:120]}", file=sys.stderr)
            user = user + CHUNK_CORRECTIVE_NOTE
    raise last_exc


def merge_summaries(client, model, summaries, context):
    """Merge per-chunk summaries into the final book summary, retrying up to twice."""
    body = "\n\n".join(f"- {s}" for s in summaries)
    user = (
        "RÉSUMÉS DES PASSAGES DU LIVRE\n"
        f"{body}\n\n"
        f"Rédigez maintenant le résumé final du livre ENTIER en français, d'environ "
        f"{SUMMARY_WORDS} mots (au moins 450), et terminez par une note de 1 à 10 sur une "
        "ligne séparée (par exemple : « Note : 8/10 »)."
    )
    last_exc = None
    for attempt in range(3):
        raise_if_stop()
        try:
            return chat_text(client, model, user, context, f"merge {attempt + 1}",
                             system_prompt=MERGE_SYSTEM_PROMPT)
        except Exception as exc:
            last_exc = exc
            print(f"  ! retrying merge after bad reply: {str(exc)[:120]}", file=sys.stderr)
            user = user + MERGE_CORRECTIVE_NOTE
    raise last_exc


def print_result(path, raw):
    """Print one result on screen, with a trailing blank line."""
    line = "=" * 72
    print(line)
    print(f"File:   {path}")
    print(f"Summary: {raw}")
    print(line)
    print(flush=True)


def already_done(output_path):
    """Return paths already successfully processed, from an existing CSV.

    Books whose row has an empty "llm output" or one starting with "[ERROR]"
    are treated as failures and are NOT skipped, so they get retried.
    """
    done = set()
    if not output_path.exists():
        return done
    with open(output_path, newline="", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 2 or row[0] == "file path":  # skip header / bad rows
                continue
            if row[1].strip() and not row[1].lstrip().startswith("[ERROR]"):
                done.add(row[0])
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="folder containing the books (.txt, scanned recursively)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"ollama model (default: {DEFAULT_MODEL})")
    parser.add_argument("--output", default="book_reviews.csv", help="output CSV path")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX,
                        help=f"context window in tokens (default: {DEFAULT_NUM_CTX}; "
                             "use 0 to auto-detect from the model)")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                        help=f"max tokens per passage when a book is chunked "
                             f"(default: {DEFAULT_CHUNK_SIZE}; must stay below --num-ctx)")
    parser.add_argument("-n", "--limit", type=int, default=0,
                        help="process at most N books, in sorted order (0 = all)")
    parser.add_argument("--verbose", action="store_true",
                        help="print extra detail: per-call timing, token counts, raw replies")
    parser.add_argument("--no-prompt-cache", action="store_true",
                        help="disable ollama's prompt cache (avoids CPU churn from KV "
                             "state saves between chunks)")
    parser.add_argument("--timeout", type=int, default=600,
                        help="per-call timeout in seconds (default: 600)")
    args = parser.parse_args()

    global VERBOSE, NO_PROMPT_CACHE, CALL_TIMEOUT
    VERBOSE = args.verbose
    NO_PROMPT_CACHE = args.no_prompt_cache
    CALL_TIMEOUT = args.timeout

    start_esc_watcher()

    folder = Path(args.folder)
    if not folder.is_dir():
        parser.error(f"folder not found: {folder}")

    files = sorted(p for p in folder.rglob("*.txt") if p.is_file())
    if args.limit:
        files = files[-args.limit:]
    if not files:
        print(f"no .txt books found under {folder}", file=sys.stderr)
        sys.exit(1)
    print(f"found {len(files)} book(s) under {folder}", file=sys.stderr)

    client = ollama.Client(timeout=args.timeout)
    context = detect_context_length(client, args.model, args.num_ctx)
    max_book_tokens = context - ANSWER_TOKEN_RESERVE
    print(f"model {args.model}: context window {context} tokens "
          f"(up to {max_book_tokens:,} tokens of book text per call)", file=sys.stderr)

    output = Path(args.output)
    # Parse the CSV if it already exists, so books processed in earlier runs
    # are skipped automatically (previously-failed books are retried).
    resume_set = already_done(output)
    if resume_set:
        print(f"skipping {len(resume_set)} file(s) already processed (found in {output})",
              file=sys.stderr)

    new_file = not output.exists()
    out_fh = open(output, "a", newline="", encoding="utf-8")
    writer = csv.writer(out_fh)
    if new_file:
        writer.writerow(["file path", "llm output"])

    processed = failed = skipped = 0
    stopped_by_user = False
    try:
        for i, path in enumerate(files, 1):
            raise_if_stop()
            if str(path) in resume_set:  # CSV stores str(path), e.g. backslashes on Windows
                skipped += 1
                continue
            print(f"[{i}/{len(files)}] {path}", file=sys.stderr)
            book_t0 = time.monotonic()
            llm_output = ""
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                est_tokens = len(text) / CHARS_PER_TOKEN
                if VERBOSE:
                    print(f"     {len(text):,} chars read, "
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
                        summaries.append(summarize_chunk(client, args.model, chunk, context))
                        if VERBOSE:
                            print(f"        -> {len(summaries[-1].split())} words",
                                  file=sys.stderr)
                    raw = merge_summaries(client, args.model, summaries, context)
                    source_for_expand = "\n\n".join(summaries)
                    mode_note = f"[CHUNKED: {len(chunks)} passages]\n"
                if len(raw.split()) < MIN_SUMMARY_WORDS:
                    print(f"     summary only {len(raw.split())} words -> asking for a longer one",
                          file=sys.stderr)
                    raw = expand_summary(client, args.model, source_for_expand, raw, context)
                    print(f"     now {len(raw.split())} words", file=sys.stderr)
                if VERBOSE:
                    print(f"     book done in {time.monotonic() - book_t0:.1f}s", file=sys.stderr)
                llm_output = raw
                print_result(path, mode_note + raw)
            except Exception as exc:
                failed += 1
                llm_output = f"[ERROR] {exc}"
                print(f"  !! failed: {exc}", file=sys.stderr)
                print_result(path, llm_output)
            writer.writerow([str(path), llm_output])
            out_fh.flush()
            processed += 1
    except StopRequested:
        stopped_by_user = True
    finally:
        out_fh.close()

    print(f"\ndone: {processed} processed, {skipped} skipped (already in CSV), {failed} failed "
          f"-> results in {output}", file=sys.stderr)
    if stopped_by_user:
        print("stopped by user (ESC pressed); the current book was not recorded and will be "
              "retried on the next run", file=sys.stderr)
    if failed:
        print("failed books have \"llm output\" starting with [ERROR]",
              file=sys.stderr)


if __name__ == "__main__":
    main()
