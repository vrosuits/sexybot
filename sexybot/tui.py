"""
Gorgeous terminal UI for SexyBot.

- Rounded unicode boxes with truecolor / 256 / 16 color support
- Emoji + ANSI colored panels for user / bot / system / status
- Live brain map (bit precision bars)
- Clean input with prompt_toolkit (history, nice editing)
- Graceful fallback if terminal is limited
"""

from __future__ import annotations
import os
import random
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from rich.console import Console, RenderableType
from rich.panel import Panel
from rich.text import Text
from rich.table import Table
from rich import box
from rich.align import Align
from rich.rule import Rule
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style

from .bitbrain import VariableBitBrain, PrecisionMap
from .quant import BitSpec
from .memory import VectorMemory
from .caches import CacheManager
from .spider import LiveSpiderState, SpiderJob  # for live top dashboard

# Color palette - sexy but readable
COLORS = {
    "user": "#ff79c6",        # hot pink
    "bot": "#50fa7b",         # mint / matrix green
    "system": "#8be9fd",      # cyan
    "accent": "#f1fa8c",      # yellow
    "brain1": "#ff5555",      # 1-bit red
    "brain2": "#ffb86c",      # 2-bit orange
    "brain4": "#f1fa8c",      # 4-bit yellow
    "brain8": "#50fa7b",      # 8-bit green
    "brain16": "#bd93f9",     # 16-bit purple
    "brain32": "#ff79c6",     # 32-bit / fp32 hot pink (full precision)
    "bg": "#282a36",          # dracula-ish
    "muted": "#6272a4",
}

EMOJIS = {
    "user": "🧑",
    "bot": "🧠",
    "learn": "🌐",
    "forage": "🦋",
    "status": "📊",
    "bits": "⚙️",
    "spark": "✨",
    "warning": "⚠️",
}

console = Console(force_terminal=True, color_system="truecolor")


@dataclass
class ChatMessage:
    role: str  # "user" | "bot" | "system"
    text: str
    meta: Optional[str] = None


class SexyUI:
    def __init__(self, brain: VariableBitBrain, memory: VectorMemory, on_command: Callable[[str], str],
                 interactive: bool = True, caches: Optional[CacheManager] = None,
                 generate_reply: Optional[Callable[[str], str]] = None,
                 spider_state: Optional["LiveSpiderState"] = None):
        self.brain = brain
        self.memory = memory
        self.caches = caches or CacheManager()
        self.on_command = on_command
        self.generate_reply = generate_reply or self._default_generate
        self.spider_state = spider_state
        self.linguist_engine = None  # set later for dynamic bit reporting
        self.history: List[ChatMessage] = []
        self._interactive = interactive
        self.session: Optional[PromptSession] = None
        if interactive:
            self.session = self._make_prompt_session()

        # Start the ANSI-driven live top dashboard refresher (so it updates while you type)
        if self.spider_state:
            self._start_live_dashboard()

    def _default_generate(self, prompt: str) -> str:
        mems = self.memory.retrieve(prompt, k=3)
        return self.brain.generate(prompt, [m.text for m in mems], conv_context=self.caches.get_conv_context())

        # Try to make terminal nice
        if os.name == "nt":
            # Windows: encourage truecolor
            os.environ.setdefault("FORCE_COLOR", "1")
            os.environ.setdefault("COLORTERM", "truecolor")

    def _make_prompt_session(self) -> PromptSession:
        hist_file = os.path.expanduser("~/.sexybot/history.txt")
        os.makedirs(os.path.dirname(hist_file), exist_ok=True)
        style = Style.from_dict({
            "prompt": "ansibrightmagenta bold",
        })
        return PromptSession(
            history=FileHistory(hist_file),
            style=style,
            message=self._get_input_prompt,
        )

    def _get_input_prompt(self) -> str:
        bits = self.brain.precision
        avg = sum(bits.as_dict().values()) / 4.0
        return f"[{avg:.1f}bit] ❯ "

    # ---------------- Rendering ----------------

    def _color_for_bits(self, b: BitSpec | int) -> str:
        try:
            bi = int(b) if isinstance(b, (int, float)) else (32 if "32" in str(b) or b == "fp32" else 16)
        except Exception:
            bi = 8
        if bi <= 1:
            return COLORS["brain1"]
        if bi == 2:
            return COLORS["brain2"]
        if bi <= 4:
            return COLORS["brain4"]
        if bi <= 8:
            return COLORS["brain8"]
        if bi <= 16:
            return COLORS["brain16"]
        return COLORS["brain32"]

    def render_brain_bar(self, region: str, bits: BitSpec | int, width: int = 18) -> Text:
        try:
            bval = int(bits) if isinstance(bits, (int, float)) else (32 if "32" in str(bits).lower() or bits == "fp32" else 8)
        except Exception:
            bval = 8
        filled = max(1, int((min(bval, 32) / 32.0) * width))
        color = self._color_for_bits(bits)
        bar = "█" * filled + "░" * (width - filled)
        t = Text()
        t.append(f"{region:13} ", style="dim")
        t.append(bar, style=color)
        label = f"{bits}b" if isinstance(bits, (int, float)) else str(bits)
        t.append(f" {label}", style=f"{color} bold")
        return t

    def render_header(self):
        term_width = shutil.get_terminal_size((100, 24)).columns
        title = Text("sexybot", style="bold magenta")
        title.append("  ", style="")
        title.append("🧠 variable-bit brain", style="cyan")
        title.append("  ", style="")
        title.append("1.58-bit dreams", style="green")

        console.print(Panel(
            Align.center(title),
            box=box.ROUNDED,
            border_style="magenta",
            width=min(term_width - 4, 110),
            padding=(0, 1),
        ))

    def render_status(self):
        stats = self.memory.stats()
        bstats = self.brain.brain_status()
        cstats = self.caches.stats() if self.caches else {}

        t = Table.grid(padding=(0, 1))
        t.add_column(style="dim", justify="right")
        t.add_column()

        prec = bstats["precision"]
        for region, bits in prec.items():
            t.add_row(region, self.render_brain_bar(region, bits))

        t.add_row("", "")
        t.add_row("memory", f"{stats['chunks']} chunks • {stats['unique_sources']} sources")
        t.add_row("plasticity", f"{bstats['tokens_trained']:,} tokens • {bstats['sources']} updates")
        t.add_row("markov", f"1g:{bstats['markov_size']['1g']} 2g:{bstats['markov_size']['2g']} 3g:{bstats['markov_size']['3g']}")

        # Context window + fancy caches
        if cstats:
            ctx = cstats.get("context", {})
            t.add_row("", "")
            t.add_row("context", f"{ctx.get('current', 0)}/{ctx.get('max', 3200)} chars • {ctx.get('turns', 0)} turns")
            hyp = cstats.get("hyper", {})
            t.add_row("hypercache", f"{hyp.get('size', 0)} entries • {hyp.get('hit_rate_pct', 0)}% hits")
            vis = cstats.get("vision", {})
            t.add_row("visioncache", f"{vis.get('visions', 0)} mental images harvested")

        panel = Panel(
            t,
            title=f"{EMOJIS['status']} synaptic map + caches",
            border_style="cyan",
            box=box.ROUNDED,
            width=62,
            padding=(0, 1),
        )
        console.print(panel)

    # ------------------------------------------------------------------
    # LIVE SPIDER DASHBOARD - fixed top region, real-time via ANSI cursor control
    # ------------------------------------------------------------------
    def _build_spider_panel(self, snapshot: dict, max_lines: int = 11) -> Panel:
        """Build the spider dashboard panel sized to occupy roughly the top 1/5."""
        snap = snapshot or {"active": [], "recent": [], "stats": {}, "running": False}
        active = snap.get("active", [])[:5]
        recent = snap.get("recent", [])[:4]
        st = snap.get("stats", {})

        t = Table(show_header=True, header_style="bold magenta", box=box.ROUNDED)
        t.add_column("URL / Page", style="cyan", no_wrap=True, max_width=46)
        t.add_column("Path", style="dim", max_width=20)
        t.add_column("Categories", style="yellow")
        t.add_column("Chunks", justify="right", style="green")

        for job in active:
            cats = " ".join(f"[{c}]" for c in job.get("categories", []))
            if "adult" in job.get("categories", []) or "erotica" in job.get("categories", []):
                cats = f"[bold #ff79c6]{cats}[/]"
            t.add_row(
                str(job.get("url", ""))[:50],
                str(job.get("path", ""))[:20],
                cats or "misc",
                str(job.get("chunks", 0)),
            )

        if recent:
            recent_line = Text("recent: ", style="dim")
            for j in recent:
                tag = "🔥" if "adult" in j.get("categories", []) or "erotica" in j.get("categories", []) else "🦋"
                recent_line.append(f"{tag}{str(j.get('domain',''))[:13]} ", style="#50fa7b")
            t.add_row("", "", recent_line, "")

        title = "🕷️ LIVE SPIDER — real-time random web + adult foraging (top 1/5)"
        if not snap.get("running"):
            title += " [stopped]"

        border = "#ff79c6" if any("adult" in (j.get("categories") or []) for j in active) else "bright_blue"

        panel = Panel(
            t,
            title=title,
            border_style=border,
            box=box.ROUNDED,
            width=min(108, shutil.get_terminal_size((100, 24)).columns - 2),
            padding=(0, 1),
        )
        return panel

    def render_spider_dashboard(self, snapshot: Optional[dict] = None):
        """Explicit print (used after messages etc)."""
        panel = self._build_spider_panel(snapshot or {}, max_lines=11)
        st = (snapshot or {}).get("stats", {})
        threads = (snapshot or {}).get("thread_count", "?")
        stats_line = Text()
        stats_line.append(f"pages:{st.get('pages',0)} ", style="cyan")
        stats_line.append(f"chunks:{st.get('chunks',0)} ", style="green")
        if st.get("adult_chunks"):
            stats_line.append(f"adult:{st.get('adult_chunks',0)} ", style="#ff79c6 bold")
        stats_line.append(f" threads:{threads} ", style="dim")
        # Dynamic fractal neural bits (can change mid-response)
        try:
            if getattr(self, 'linguist_engine', None):
                changes = self.linguist_engine.get_last_bit_changes()
                if changes:
                    last = changes[-1]
                    stats_line.append(f" bits:{last[1]} ", style="yellow")
        except Exception:
            pass
        stats_line.append("fractal dynamic-bit NN", style="magenta italic")
        console.print(panel)
        console.print(stats_line)
        console.print()

    def _start_live_dashboard(self):
        """Start background thread that keeps the top spider box live-updating
        using ANSI cursor save/restore so you can type and chat while it refreshes."""
        if not getattr(self, "spider_state", None):
            return
        self._dash_stop = threading.Event()
        self._dash_thread = threading.Thread(target=self._live_dashboard_loop, daemon=True, name="top-spider")
        self._dash_thread.start()

    def _live_dashboard_loop(self):
        """ANSI cursor magic: overwrite only the top ~11 lines in real time."""
        height = 11
        while not self._dash_stop.is_set():
            try:
                snap = self.spider_state.get_snapshot()
                panel = self._build_spider_panel(snap, max_lines=height)

                # Capture the panel render as text (fixed height)
                with console.capture() as capture:
                    console.print(panel, height=height, crop=True, overflow="crop")

                content = capture.get()

                # ANSI: save cursor, go to top-left, write the panel block, restore cursor
                # This lets the prompt_toolkit input line at the bottom keep working.
                sys.stdout.write("\033[s")          # save cursor
                sys.stdout.write("\033[1;1H")       # move to absolute top-left
                sys.stdout.write(content)
                sys.stdout.write("\033[u")          # restore cursor
                sys.stdout.flush()
            except Exception:
                # Never kill the refresher thread
                pass
            time.sleep(0.85)  # ~1 update per second is plenty for "real-time" feel

    def stop_live_dashboard(self):
        if getattr(self, "_dash_stop", None):
            self._dash_stop.set()

    def _role_style(self, role: str) -> tuple[str, str]:
        if role == "user":
            return COLORS["user"], EMOJIS["user"]
        if role == "bot":
            return COLORS["bot"], EMOJIS["bot"]
        return COLORS["system"], EMOJIS.get("spark", "•")

    def add_message(self, role: str, text: str, meta: Optional[str] = None):
        self.history.append(ChatMessage(role, text, meta))
        self._print_message(role, text, meta)

    def _stream_bot_reply(self, reply_gen, meta: Optional[str] = None):
        """Stream the response.
        - Chunks are printed with markup=False (and markup stripped) for safety.
          This prevents MarkupError when the generator splits a marked-up response
          across yields (unbalanced [/] tags).
        - Full text (with original Rich markup for colors) is kept for history.
        - Rich console still enables ANSI truecolor/256/16 for the overall UI and
          any later re-renders of history panels (from_markup will color them).
        - Speed is computed and shown.
        """
        color, emoji = self._role_style("bot")
        header = Text(f"{emoji} bot", style=f"bold {color}")
        if meta:
            header.append(f"  {meta}", style="dim")

        # Print header + separator for the streaming response area.
        # The actual (plain) text will stream directly below this.
        console.print(header)
        console.print("─" * min(80, shutil.get_terminal_size((100, 24)).columns - 10), style=color)

        start = time.time()
        full = ""
        chunks = 0
        last_rate = 0.0
        try:
            for chunk in reply_gen:
                if not chunk:
                    continue
                # Strip Rich markup for this live chunk (safe plain text print)
                plain = re.sub(r'\[/?[^\]]*\]', '', chunk)
                console.print(plain, end="", markup=False, highlight=False, soft_wrap=True)
                full += chunk  # preserve original markup for history/colors
                chunks += 1
                elapsed = max(0.001, time.time() - start)
                last_rate = len(full) / elapsed
                if chunks % 6 == 0:
                    # Live rate on its own line so it doesn't intersperse inside the bot's response text.
                    # (The final speed is always shown cleanly after the block.)
                    console.print(f"\n[dim]… {last_rate:.0f} ch/s[/]", end="", markup=True)
        except Exception as e:
            console.print(f"\n[error in stream: {e}]", markup=False)
        console.print("\n")

        speed_note = f"streamed ~{last_rate:.0f} chars/s ({len(full)} chars in {max(0.001, time.time()-start):.2f}s)"

        self.caches.record_turn("bot", full)
        self.history.append(ChatMessage("bot", full, meta=speed_note))
        console.print(Text(f"[{speed_note}]", style="dim"))

    def _print_message(self, role: str, text: str, meta: Optional[str] = None):
        color, emoji = self._role_style(role)
        label = f"{emoji} {role}"
        header = Text(label, style=f"bold {color}")
        if meta:
            header.append(f"  {meta}", style="dim")

        # Support Rich markup and ANSI in bot responses (truecolor / 256 / 16 auto via Rich)
        if role == "bot":
            try:
                content = Text.from_markup(text)
            except Exception:
                content = Text(text, style="white")
            if random.random() < 0.15:
                content.stylize("italic", 0, min(12, len(text)))
        else:
            content = Text(text, style="white")

        panel = Panel(
            content,
            title=header,
            border_style=color,
            box=box.ROUNDED,
            padding=(0, 1),
            width=min(100, shutil.get_terminal_size((100, 24)).columns - 6),
        )
        console.print(panel)

    def print_system(self, text: str):
        self.add_message("system", text)

    def print_welcome(self):
        console.clear()
        self.render_header()
        console.print()
        self.print_system(
            "Welcome to SexyBot — Fractal Dynamic-Bit Neural Engine + Pattern Navigator (with ethics).\n"
            "Improved pattern recognition (syntactic + neural + self-similar + ethics constraints) to find the\n"
            'most relevant, controlled, "perfect" response. Neural bits still change mid-response.\n'
            "ANSI colors (true/256/16 via Rich — bot responses can include colored markup). Streams with speed.\n"
            "Top panel = live spider. Type normally for clean streamed reply + speed note."
        )
        console.print()
        self.render_status()
        console.print(Rule(style="dim"))
        console.print()

    # ---------------- Main loop ----------------

    def run(self):
        self.print_welcome()

        if not self._interactive or self.session is None:
            console.print("[yellow]Non-interactive mode. Use the full 'sexybot' command for live chat.[/]")
            return

        while True:
            try:
                user_input = self.session.prompt().strip()
            except (EOFError, KeyboardInterrupt):
                self.stop_live_dashboard()
                console.print("\n[dim]goodbye, synapses sleeping...[/]")
                break

            if not user_input:
                continue

            # Handle slash commands locally
            if user_input.startswith("/"):
                if user_input in {"/quit", "/exit", "/q"}:
                    self.stop_live_dashboard()
                    console.print("[dim]bye[/]")
                    break
                if user_input == "/help":
                    self._show_help()
                    continue
                if user_input == "/status":
                    self.render_status()
                    continue
                if user_input == "/clear":
                    self.history.clear()
                    console.clear()
                    self.render_header()
                    console.print()
                    continue

                # Everything else (learn, forage, bits, spider control...) goes through the controller
                reply = self.on_command(user_input)
                if reply:
                    self.add_message("system", reply)
                continue

            # Normal chat turn
            self.add_message("user", user_input)
            self.caches.record_turn("user", user_input)

            try:
                reply = self.generate_reply(user_input)
            except Exception as e:
                reply = f"my variable-bit circuits glitched a little: {e}"

            mems = self.memory.retrieve(user_input, k=2)
            meta = f"ctx {len(self.caches.get_conv_context())} turns • {len(mems)} mems" if mems else None

            if hasattr(reply, '__iter__') and not isinstance(reply, (str, bytes)):
                # Streaming path (generator from linguist.stream_respond) — never pass generator to record_turn
                self._stream_bot_reply(reply, meta)
            else:
                self.caches.record_turn("bot", reply)
                self.add_message("bot", reply, meta=meta)

    def _show_help(self):
        help_text = """
[bold cyan]/learn <url>[/bold cyan]         — ingest (HTML or XML)
[bold cyan]/spider <url>[/bold cyan]       — live spider target
[bold cyan]/spider-status[/bold cyan] /stop/start
[bold cyan]/threads 12[/bold cyan]         — change live thread count (slow ↔ super fast)
[bold cyan]/speed fast[/bold cyan]         — learning speed (slow/normal/fast/super/insane)
[bold cyan]/clear-brain[/bold cyan]        — wipe memory + brain + caches completely
[bold cyan]/prefix ...[/bold cyan]         — set prompt personality prefix
[bold cyan]/parse what is X?[/bold cyan]   — show how the English syntactic parser sees your input
[bold cyan]/bits ...[/bold cyan] / [bold cyan]/context N[/bold cyan] / [bold cyan]/caches[/bold cyan] / [bold cyan]/status[/bold cyan]

Core: English parser + FractalPatternNavigator (ethics constraints, improved multi-signal pattern rec).
Finds the "perfect" (relevant + ethical + coherent) response via fractal self-similar navigation.
Neural + dynamic bits (change even in one response). Streams output with live speed (chars/s).
Full ANSI color support (truecolor/256/16 — bot can emit colored text; auto-adapts).

Normal prompts → clean streamed reply + speed. Top spider box independent.
"""
        console.print(Panel(help_text.strip(), title="commands", border_style="yellow", box=box.ROUNDED))
