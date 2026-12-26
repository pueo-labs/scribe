"""Typed command boundaries for transcript extras, comparison, and glossary CLI commands."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import typer
from rich.markup import escape
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from scribe.cli.notes_progress import notes_progress
from scribe.exceptions import ScribeError
from scribe.utils.ollama_models import DEFAULT_OLLAMA_MODEL
from scribe.utils.theme import ScribeTheme, file_link, file_uri
from scribe.utils.transcript_loader import is_supported_transcript_file, load_transcript_text

if TYPE_CHECKING:
    from scribe.models.config import ScribeConfig as ScribeConfigType


@dataclass(frozen=True, slots=True)
class ExtrasCommandDeps:
    """Explicit runtime collaborators for joke, meme, notes, compare, and vocab commands."""

    console: Any
    show_banner: Callable[[Any], None]
    config_factory: Callable[[], ScribeConfigType]
    generate_transcript_joke: Callable[..., Any]
    exit_on_cli_error: Callable[..., NoReturn]


def run_joke_command(
    transcript_file: Path,
    *,
    spice: int | None,
    archetype: str | None,
    provider: str | None,
    bakeoff: bool | None,
    deps: ExtrasCommandDeps,
) -> None:
    """Execute `scribe joke` behind an explicit typed boundary."""
    console = deps.console
    try:
        if not is_supported_transcript_file(transcript_file):
            console.print(
                "[bold red]Error:[/bold red] File must be a text file (.txt, .md, or .docx transcript)"
            )
            raise typer.Exit(1)

        deps.show_banner(console)
        panel_lines = [f"[white]{transcript_file.name}[/white]", "[dim]joke[/dim]"]
        console.print(Panel.fit("\n".join(panel_lines), border_style="cyan", padding=(0, 1)))
        console.print()

        from scribe.utils.joke_generator import HumorConfig

        humor_config = HumorConfig.from_env()
        if spice is not None:
            if 0 <= spice <= 10:
                humor_config.spice_level = spice
            else:
                console.print(
                    f"[bold yellow]Warning:[/bold yellow] Invalid spice level {spice} (must be 0-10), using default"
                )
        if archetype is not None:
            humor_config.archetype = archetype

        enable_bakeoff = (
            bakeoff
            if bakeoff is not None
            else os.getenv("SCRIBE_ENABLE_JOKE_BAKEOFF", "false").lower() == "true"
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[cyan]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task("Generating joke...", total=None)

            if enable_bakeoff:
                from scribe.utils.joke_bakeoff import run_joke_bakeoff

                transcript = load_transcript_text(transcript_file)
                try:
                    bakeoff_result = run_joke_bakeoff(transcript, humor_config)
                    joke_text = bakeoff_result["joke"]
                    console.print()
                    console.print(f"[bold cyan]Joke:[/bold cyan] {escape(joke_text)}")
                    console.print()
                    return
                except Exception as exc:
                    console.print(
                        f"[yellow]Bake-off failed: {escape(str(exc))}, falling back to single provider[/yellow]"
                    )
                    enable_bakeoff = False

            if not enable_bakeoff:
                result = deps.generate_transcript_joke(
                    transcript_file, humor_config, provider_name=provider
                )
                console.print()
                if result:
                    joke_text, _comedy_style = result
                    console.print(f"[bold cyan]Joke:[/bold cyan] {escape(joke_text)}")
                    console.print()
                else:
                    console.print("[bold yellow]Warning:[/bold yellow] Failed to generate joke")
                    console.print("[dim]Check the selected provider and its API key[/dim]")
                    raise typer.Exit(1)

    except typer.Exit:
        raise
    except ScribeError as exc:
        deps.exit_on_cli_error(exc, log_unexpected=False)
    except Exception as exc:
        deps.exit_on_cli_error(exc)


def run_meme_command(
    transcript_file: Path,
    *,
    output: Path | None,
    spice: int | None,
    show_reasoning: bool,
    provider: str | None,
    bakeoff: bool | None,
    deps: ExtrasCommandDeps,
) -> None:
    """Execute `scribe meme` behind an explicit typed boundary."""
    console = deps.console
    try:
        if not is_supported_transcript_file(transcript_file):
            console.print(
                "[bold red]Error:[/bold red] File must be a text file (.txt, .md, or .docx transcript)"
            )
            raise typer.Exit(1)

        deps.show_banner(console)
        panel_lines = [f"[white]{transcript_file.name}[/white]", "[dim]meme[/dim]"]
        console.print(Panel.fit("\n".join(panel_lines), border_style="cyan", padding=(0, 1)))
        console.print()

        from scribe.utils.meme_generator import MemeConfig, generate_meeting_meme

        meme_config = MemeConfig.from_env()
        if spice is not None:
            if 0 <= spice <= 10:
                meme_config.spice_level = spice
            else:
                console.print(
                    f"[bold yellow]Warning:[/bold yellow] Invalid spice level {spice} (must be 0-10), using default"
                )

        with Progress(
            SpinnerColumn(),
            TextColumn("[cyan]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task("Generating meme...", total=None)

            enable_bakeoff = (
                bakeoff
                if bakeoff is not None
                else os.getenv("SCRIBE_ENABLE_MEME_BAKEOFF", "false").lower() == "true"
            )

            if output:
                meme_result = generate_meeting_meme(
                    transcript_file,
                    output_dir=output.parent if output.parent != Path(".") else None,
                    api_key=None,
                    config=meme_config,
                    show_reasoning=show_reasoning,
                    provider_name=provider,
                    enable_bakeoff=enable_bakeoff,
                )
                if meme_result:
                    meme_path = (
                        meme_result["final_path"] if isinstance(meme_result, dict) else meme_result
                    )
                    if output != meme_path:
                        shutil.move(str(meme_path), str(output))
                        meme_path = output
                else:
                    meme_path = None
            else:
                meme_result = generate_meeting_meme(
                    transcript_file,
                    api_key=None,
                    config=meme_config,
                    show_reasoning=show_reasoning,
                    provider_name=provider,
                    enable_bakeoff=enable_bakeoff,
                )
                meme_path = (
                    meme_result["final_path"]
                    if (meme_result and isinstance(meme_result, dict))
                    else meme_result
                )

        console.print()

        if not meme_path:
            console.print("[bold yellow]Warning:[/bold yellow] Failed to generate meme")
            console.print("[dim]Check the configured concept and image providers[/dim]")
            raise typer.Exit(1)

        attempts = meme_result.get("attempts", []) if isinstance(meme_result, dict) else []

        console.print()
        console.print(file_link("Meme:", str(meme_path)))

        if len(attempts) > 1:
            console.print(f"\n[{ScribeTheme.ACCENT}]All Attempts:[/{ScribeTheme.ACCENT}]")
            for attempt in attempts:
                score_str = f"{attempt['score']:.1f}/10" if attempt["score"] is not None else "N/A"
                attempt_path = attempt["path"]
                console.print(
                    f"  Attempt {attempt['attempt']} (score: {score_str}): "
                    f"[link={file_uri(attempt_path)}]{attempt_path}[/link]"
                )
        console.print()

    except typer.Exit:
        raise
    except ScribeError as exc:
        deps.exit_on_cli_error(exc, log_unexpected=False)
    except Exception as exc:
        deps.exit_on_cli_error(exc)


def run_notes_comparison(
    transcript_file: Path,
    providers_arg: str | None,
    judge_arg: str | None,
    *,
    console: Any,
) -> None:
    """Shared comparison runner for `scribe compare` and `scribe notes --compare`."""
    from scribe.utils.notes_eval import (
        detect_availability,
        format_scorecard,
        resolve_compare_plan,
        run_notes_eval,
        summarize_verdict,
    )

    avail = detect_availability()
    specs, judge = resolve_compare_plan(providers_arg, judge_arg, avail)
    if not specs:
        console.print(
            "[bold red]Error:[/bold red] nothing to compare - no cloud API keys and "
            "no local Ollama models found."
        )
        console.print(
            f"[dim]Pull a local model (e.g. `ollama pull {DEFAULT_OLLAMA_MODEL}`) or set an API key.[/dim]"
        )
        raise typer.Exit(1)

    transcript_text = load_transcript_text(transcript_file)
    if judge:
        plan_suffix = f"   judge={judge}"
    else:
        plan_suffix = "   (shape only; factual quality not assessed)"
    plan = ", ".join(specs) + plan_suffix
    console.print(f"[dim]comparing:[/dim] {plan}")
    console.print()

    with Progress(
        SpinnerColumn(),
        TextColumn("[cyan]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("Scoring providers...", total=None)
        results = run_notes_eval(transcript_text, specs, judge_spec=judge)

    console.print(format_scorecard(results))
    console.print()

    verdict = summarize_verdict(results)
    if verdict:
        console.print(f"[bold cyan]->[/bold cyan] {verdict}")
        console.print()

    for result in results:
        if not result.ok:
            console.print(f"[yellow]{result.spec} failed:[/yellow] {result.error}")


def run_notes_command(
    transcript_file: Path,
    *,
    output: Path | None,
    model: str | None,
    provider: str | None,
    compare: str | None,
    judge: str | None,
    evidence: bool,
    deps: ExtrasCommandDeps,
    comparison_runner: Callable[[Path, str | None, str | None], None] | None = None,
) -> None:
    """Execute `scribe notes` behind an explicit typed boundary."""
    console = deps.console
    try:
        if not is_supported_transcript_file(transcript_file):
            console.print(
                "[bold red]Error:[/bold red] File must be a text file (.txt, .md, or .docx transcript)"
            )
            raise typer.Exit(1)

        config = deps.config_factory()

        deps.show_banner(console)
        panel_lines = [
            f"[white]{transcript_file.name}[/white]",
            "[dim]notes | compare[/dim]" if compare else "[dim]notes[/dim]",
        ]
        console.print(Panel.fit("\n".join(panel_lines), border_style="cyan", padding=(0, 1)))
        console.print()

        if compare:
            if comparison_runner is not None:
                comparison_runner(transcript_file, compare, judge)
            else:
                run_notes_comparison(transcript_file, compare, judge, console=console)
            return

        from scribe.utils.notes_generator import NotesGenerator

        notes_model = model or config.notes_model
        notes_generator = NotesGenerator(
            api_key=None,
            model=notes_model,
            provider_name=provider,
        )

        with notes_progress(console) as report_phase:
            notes_path = notes_generator.generate_notes(
                transcript_file,
                output,
                progress_callback=report_phase,
                evidence=evidence,
            )

        console.print()
        abs_path = notes_path.absolute()
        console.print(f"[bold cyan]Notes:[/bold cyan] [link={file_uri(abs_path)}]{abs_path}[/link]")
        console.print()

    except typer.Exit:
        raise
    except ScribeError as exc:
        deps.exit_on_cli_error(exc, log_unexpected=False)
    except Exception as exc:
        deps.exit_on_cli_error(exc)


def run_compare_command(
    transcript_file: Path,
    *,
    providers: str,
    judge: str,
    deps: ExtrasCommandDeps,
    comparison_runner: Callable[[Path, str | None, str | None], None] | None = None,
) -> None:
    """Execute `scribe compare` behind an explicit typed boundary."""
    console = deps.console
    try:
        if not is_supported_transcript_file(transcript_file):
            console.print(
                "[bold red]Error:[/bold red] File must be a text file (.txt, .md, or .docx)"
            )
            raise typer.Exit(1)

        deps.show_banner(console)
        console.print(
            Panel.fit(
                f"[white]{transcript_file.name}[/white]\n[dim]compare[/dim]",
                border_style="cyan",
                padding=(0, 1),
            )
        )
        console.print()

        if comparison_runner is not None:
            comparison_runner(transcript_file, providers, judge)
        else:
            run_notes_comparison(transcript_file, providers, judge, console=console)

    except typer.Exit:
        raise
    except ScribeError as exc:
        deps.exit_on_cli_error(exc, log_unexpected=False)
    except Exception as exc:
        deps.exit_on_cli_error(exc)


def run_vocab_learn_command(
    edited: Path,
    original: Path,
    glossary: str,
    *,
    min_count: int,
    assume_yes: bool,
    console: Any,
) -> None:
    """Propose glossary entries from a corrected transcript and save the accepted ones."""
    from scribe.paths import vocabulary_dirs
    from scribe.utils import vocab_learn
    from scribe.utils.vocabulary import (
        _SAFE_GLOSSARY_NAME,
        CustomVocabulary,
        _bundled_glossary_dir,
    )

    muted = ScribeTheme.TEXT_MUTED
    try:
        if not _SAFE_GLOSSARY_NAME.match(glossary):
            raise ValueError("--to needs a glossary name made of letters, digits, '.', '-' or '_'")
        # A new file would hide a glossary of the same name found later in the search.
        folders = vocabulary_dirs()
        target = next(
            (path for folder in folders if (path := folder / f"{glossary}.txt").exists()),
            folders[0] / f"{glossary}.txt",
        )
        if any((folder / f"{glossary}.json").exists() for folder in folders):
            raise ValueError(f"{glossary} is a JSON glossary; choose another name with --to")
        if not target.exists() and any(_bundled_glossary_dir().glob(f"{glossary}.*")):
            raise ValueError(f"{glossary} comes with Scribe; choose another name with --to")
        existing = CustomVocabulary.from_file(target) if target.exists() else CustomVocabulary()
        result = vocab_learn.learn(
            vocab_learn.load_words(original), vocab_learn.load_words(edited), min_count=min_count
        )
    except (OSError, ValueError) as exc:
        console.print(f"[{ScribeTheme.ERROR}]{escape(str(exc))}[/{ScribeTheme.ERROR}]")
        raise typer.Exit(1) from exc

    if not result.original_words or not result.corrected_words:
        console.print("[yellow]One of the transcripts has no words to compare.[/yellow]")
        raise typer.Exit(1)
    share = result.changed_words / result.corrected_words
    console.print(
        f"You changed about {result.changed_words} of {result.corrected_words} words ({share:.1%})."
    )
    if share > 0.5:
        console.print("[yellow]These do not look like two versions of one transcript.[/yellow]")
        raise typer.Exit(1)

    chosen = []
    ask = sys.stdin.isatty() and not assume_yes
    for item in result.proposals:
        times = "once" if item.count == 1 else f"{item.count} times"
        line = f'  "{escape(item.heard)}" -> [bold]{escape(item.term)}[/bold]'
        note = f"; caution: {item.caution}" if item.caution else ""
        console.print(f"{line} [{muted}]({times}{note})[/{muted}]")
        if ask:
            if typer.confirm("  Add this?", default=item.caution is None):
                chosen.append(item)
        elif assume_yes and item.caution is None:
            chosen.append(item)
    if not result.proposals:
        console.print("No name or term was fixed often enough to propose. Try --min-count 1.")
        return

    lines, skipped = vocab_learn.accept(existing, chosen)
    for reason in skipped:
        console.print(f"[yellow]Not added: {escape(reason)}[/yellow]")
    if not chosen and not ask:
        console.print(
            "Nothing was saved. Run this in a terminal to choose, or add --yes to save entries "
            "without a caution."
        )
    if not lines:
        return
    try:
        vocab_learn.append_lines(target, lines)
    except OSError as exc:
        console.print(f"[{ScribeTheme.ERROR}]{escape(str(exc))}[/{ScribeTheme.ERROR}]")
        raise typer.Exit(1) from exc
    console.print(f"Added {len(lines)} terms to {escape(str(target))}")
    console.print(f"[{muted}]Use it with: scribe transcribe FILE --vocab {glossary}[/{muted}]")


def run_vocab_command(name: str | None, *, console: Any) -> None:
    """Execute `scribe vocab` to list or inspect domain glossaries."""
    from scribe.paths import vocabulary_dirs
    from scribe.utils.vocabulary import CustomVocabulary, _bundled_glossary_dir

    if name:
        try:
            vocab = CustomVocabulary.load(name)
        except FileNotFoundError as exc:
            console.print(f"[{ScribeTheme.ERROR}]{exc}[/{ScribeTheme.ERROR}]")
            raise typer.Exit(1)
        console.print(
            f"[bold {ScribeTheme.PRIMARY_BRIGHT}]{name}[/bold {ScribeTheme.PRIMARY_BRIGHT}] "
            f"[{ScribeTheme.TEXT_MUTED}]{len(vocab)} terms, "
            f"{len(vocab.aliases)} with aliases[/{ScribeTheme.TEXT_MUTED}]"
        )
        for word in vocab.words:
            term = escape(word)
            variants = [escape(item) for item in vocab.aliases.get(word, [])]
            if variants:
                console.print(
                    f"  [{ScribeTheme.TEXT_PRIMARY}]{term}[/{ScribeTheme.TEXT_PRIMARY}] "
                    f"[{ScribeTheme.TEXT_MUTED}]<- {', '.join(variants)}[/{ScribeTheme.TEXT_MUTED}]"
                )
            else:
                console.print(f"  [{ScribeTheme.TEXT_PRIMARY}]{term}[/{ScribeTheme.TEXT_PRIMARY}]")
        return

    console.print(f"[bold {ScribeTheme.SECONDARY}]glossaries[/bold {ScribeTheme.SECONDARY}]")
    found = False
    sources = [("user", root) for root in vocabulary_dirs()]
    sources.append(("bundled", _bundled_glossary_dir()))
    for label, root in sources:
        if not root.exists():
            continue
        for path in sorted(root.glob("*.txt")) + sorted(root.glob("*.json")):
            found = True
            console.print(
                f"  [{ScribeTheme.PRIMARY}]{escape(path.stem)}[/{ScribeTheme.PRIMARY}] "
                f"[{ScribeTheme.TEXT_MUTED}]({label})[/{ScribeTheme.TEXT_MUTED}]"
            )
    if not found:
        console.print(
            f"  [{ScribeTheme.TEXT_MUTED}]none; add .txt/.json files under "
            f"{vocabulary_dirs()[0]}/[/{ScribeTheme.TEXT_MUTED}]"
        )
    else:
        console.print(
            f"[{ScribeTheme.TEXT_MUTED}]Custom glossaries folder: {vocabulary_dirs()[0]}/ "
            f"(use with --vocab <name>)[/{ScribeTheme.TEXT_MUTED}]"
        )
