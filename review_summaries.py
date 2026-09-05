#!/usr/bin/env python3
"""Interactively review the book summaries stored in the output spreadsheet.

Presents every book whose "review" column is still empty, one at a time: the
book count, then its folder and file name (without the .txt), then the stored
summary, then the input instructions.  The user presses a single key
(no Enter needed)

The screen is cleared before each book is presented, so every review
starts on a clean screen.

  0-9   a quality rating for the book (stored in the "review" column);
  e     bad entry: the row is removed from the spreadsheet and appended to
        the error file, so the errors stay trackable;
  q     quit (everything entered so far is already saved).

The book title and summary are also read aloud (Windows TTS, French voice
when installed); pressing any key stops the reading immediately.  Use
--tts to enable (off by default).

Books with a non-empty "review" column are skipped, so the script resumes
exactly where the previous session left off.  Rows whose stored reply starts
with "[ERROR]" (summarizer failures) are moved to the error file on startup
instead of being presented.  The spreadsheet is rewritten (and the error file
appended) after every single entry, so progress survives a crash or Ctrl-C.

The "review" column is added to the spreadsheet on first use;
summarize_books.py preserves it (it keeps all columns of every row), so a
later summarization run does not wipe the ratings.

Usage examples:
  python review_summaries.py                       # review book_reviews.xlsx
  python review_summaries.py -o out.xlsx -e out_errors.csv
"""

import argparse
import base64
import csv
import datetime
import os
import subprocess
import sys
import threading
from pathlib import Path

import summarize_books as S

ERRORS_HEADER = ("file path", "llm output", "review", "date")

_tts_proc = None  # in-flight TTS process, killed as soon as a key is pressed


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _clear_screen():
    """Clear the terminal (cls on Windows, clear elsewhere)."""
    os.system("cls" if os.name == "nt" else "clear")


def _review_index(header):
    """Return the index of the "review" column, appending it if absent."""
    for i, name in enumerate(header):
        if name.strip().lower() == "review":
            return i
    header.append("review")
    return len(header) - 1


def append_error(errors_path, path, llm_output, review):
    """Append one row to the error file (created with a header on first use)."""
    new = not errors_path.exists() or errors_path.stat().st_size == 0
    with open(errors_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new:
            writer.writerow(ERRORS_HEADER)
        writer.writerow([path, llm_output, review, now()])


def _read_key():
    """Read a single keypress without requiring Enter.

    Windows console keys are read with msvcrt; on Unix the terminal is put in
    raw mode for one char.  When stdin is not a terminal (piped input) this
    falls back to reading a whole line, so the script stays scriptable and
    testable; EOF counts as quit.
    """
    if not sys.stdin.isatty():
        try:
            return input().strip().lower()
        except EOFError:
            return "q"
    try:
        import msvcrt  # Windows console: getwch returns the key directly
        return msvcrt.getwch().lower()
    except ImportError:
        pass
    except Exception:
        # msvcrt present but not attached to a real console: line fallback.
        return input().strip().lower()
    try:
        import termios, tty  # Unix: raw mode for a single char
    except ImportError:
        return input().strip().lower()
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return "q" if not ch else ch.lower()


def _speak(text):
    """Read `text` aloud in the background (WinRT speech synthesis via PowerShell).

    A French voice is preferred when one is installed (matched on the fr-*
    language tag), otherwise the default voice is used.  The modern voices
    installed via Windows Settings (Time & language > Speech > Add voices),
    such as the natural French ones, are OneCore voices that only the WinRT
    API (Windows.Media.SpeechSynthesis) can use — the legacy SAPI
    (System.Speech) sees just the classic desktop voices — so this speaks
    through WinRT.  The text is passed base64-encoded because Windows
    PowerShell re-tokenizes command-line arguments on whitespace, which
    would truncate a plain text argument.  Returns immediately: the reading
    continues while the user reads the screen, and _stop_speech() cuts it
    off the moment a key is pressed.  No-op on systems without Windows
    PowerShell.
    """
    global _tts_proc
    if not text.strip():
        return
    _stop_speech()
    b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
    cmd = ("& { " + _TTS_SETUP + "; "
           "$t = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($args[0])); "
           "$op = $synth.SynthesizeTextToStreamAsync($t); "
           "$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | "
           "Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 "
           "-and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | "
           "Select-Object -First 1; "
           "$task = $asTask.MakeGenericMethod("
           "[Windows.Media.SpeechSynthesis.SpeechSynthesisStream]).Invoke($null, @($op)); "
           "$task.Wait(); "
           "$stream = $task.Result; "
           "$asStream = [System.IO.WindowsRuntimeStreamExtensions].GetMethods() | "
           "Where-Object { $_.Name -eq 'AsStreamForRead' -and $_.GetParameters().Count -eq 1 } | "
           "Select-Object -First 1; "
           "$wav = Join-Path $env:TEMP 'review_tts.wav'; "
           "try { $fs = [System.IO.File]::Create($wav); "
           "$asStream.Invoke($null, @($stream)).CopyTo($fs); $fs.Close(); $stream.Dispose(); "
           "$p = New-Object System.Media.SoundPlayer; $p.SoundLocation = $wav; $p.Load(); "
           "$p.PlaySync(); $p.Dispose() } finally { Remove-Item $wav -ErrorAction SilentlyContinue } }")
    try:
        proc = subprocess.Popen(["powershell", "-NoProfile", "-Command", cmd, b64],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        return  # no Windows PowerShell: TTS unavailable, stay silent
    _tts_proc = proc

    def _wait():
        global _tts_proc
        try:
            proc.wait(timeout=1800)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        finally:
            if _tts_proc is proc:
                _tts_proc = None

    threading.Thread(target=_wait, daemon=True).start()


def _stop_speech():
    """Kill the in-flight TTS process, if any (called once a key is pressed)."""
    proc = _tts_proc
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
        except Exception:
            pass


# Shared by _speak() and _tts_voice(): set up a WinRT SpeechSynthesizer and
# prefer an installed French voice (matched on the fr-* language tag).
# PowerShell 5.1 projects WinRT awkwardly: AllVoices comes back null and
# extension methods do not bind on the returned COM objects, so this reaches
# them through reflection.  Leaves $synth ready with the voice selected.
_TTS_SETUP = (
    "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
    "$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, "
    "Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]; "
    "$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer; "
    "$av = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]"
    ".GetProperty('AllVoices').GetValue($synth, $null); "
    "$fr = @($av) | Where-Object { $_.Language -like 'fr-*' } | "
    "Select-Object -First 1; "
    "if ($fr) { $synth.Voice = $fr }"
)


def _tts_voice():
    """Return (name, language) of the voice _speak() will use, or None."""
    cmd = ("& { " + _TTS_SETUP + "; "
           "Write-Output ($synth.Voice.DisplayName + '|' + $synth.Voice.Language) }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                             capture_output=True, text=True, timeout=30)
        name, _, culture = out.stdout.strip().partition("|")
        return (name, culture) if name else None
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", default="book_reviews.xlsx",
                        help="output spreadsheet to review (default: book_reviews.xlsx)")
    parser.add_argument("-e", "--errors", default=None,
                        help="error file to append bad entries to "
                             "(default: <output stem>_errors.csv)")
    parser.add_argument("--tts", action=argparse.BooleanOptionalAction, default=False,
                        help="read the book title and summary aloud (Windows; "
                             "default: off, pass --tts to enable; auto-disabled "
                             "when input is piped)")
    args = parser.parse_args()

    output = Path(args.output)
    errors = Path(args.errors) if args.errors else \
        output.with_name(output.stem + "_errors.csv")
    if not output.exists():
        print(f"no output file found: {output}", file=sys.stderr)
        sys.exit(1)

    header, rows = S._load_rows(output)
    ridx = _review_index(header)

    # Move summarizer-failure rows ([ERROR]) to the error file on startup:
    # they are not summaries to rate, and keeping them would bury the errors.
    kept, moved = [], 0
    for row in rows:
        if len(row) > 1 and row[1].lstrip().startswith("[ERROR]"):
            append_error(errors, row[0], row[1], "error")
            moved += 1
            print(f"  moved [ERROR] row to {errors}: {row[0]}", file=sys.stderr)
        else:
            kept.append(row)
    rows = kept

    pending = [r for r in rows
               if not (len(r) > ridx and str(r[ridx]).strip())]
    print(f"{len(rows)} entries, {len(pending)} to review, "
          f"{moved} [ERROR] row(s) moved to {errors}", file=sys.stderr)
    if not pending:
        print("all entries already reviewed", file=sys.stderr)
        S._save_rows(output, rows, header)
        return

    rated = errors_marked = 0
    use_tts = args.tts and sys.stdin.isatty()
    if use_tts:
        voice = _tts_voice()
        if voice:
            french = voice[1].lower().startswith("fr")
            print(f"TTS: {voice[0]} ({voice[1]})"
                  + ("" if french else
                     " - not a French voice: install one in Windows Settings "
                     "(Time & language > Speech > Add voices > French) for "
                     "proper French pronunciation"),
                  file=sys.stderr)
    try:
        for i, row in enumerate(pending, 1):
            _clear_screen()
            book_path = Path(row[0])
            folder = str(book_path.parent)
            if folder == ".":
                folder = ""  # bare file name: no folder line
            print(f"[{i}/{len(pending)}]")
            print()
            if folder:
                print(folder)
                print()  # blank line after the folder name
            print(book_path.stem)
            print()
            print(row[1])
            print()
            if use_tts:
                _speak(f"{book_path.stem}. {row[1]}")
            while True:
                sys.stdout.write("  rating (0-9), e = bad entry, q = quit (no Enter needed): ")
                sys.stdout.flush()
                answer = _read_key()
                _stop_speech()  # a key was pressed: cut the reading short
                if answer == "q":
                    return  # finally block still saves
                if answer == "e":
                    append_error(errors, row[0], row[1], "e")
                    rows.remove(row)
                    S._save_rows(output, rows, header)
                    errors_marked += 1
                    print(f"  moved to {errors} (bad entry)", file=sys.stderr)
                    break
                if answer in "0123456789":
                    while len(row) <= ridx:
                        row.append("")
                    row[ridx] = answer
                    S._save_rows(output, rows, header)
                    rated += 1
                    print(f"  rated {answer}", file=sys.stderr)
                    break
                print("  invalid key: press 0-9, e, or q", file=sys.stderr)
    except KeyboardInterrupt:
        print("\ninterrupted - progress saved", file=sys.stderr)
    finally:
        S._save_rows(output, rows, header)

    print(f"\ndone: {rated} rated, {errors_marked} bad entry(ies) moved to "
          f"{errors}, results in {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
