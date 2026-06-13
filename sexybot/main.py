"""
sexybot entry point.

- Loads / creates brain + memory
- Bootstraps a little knowledge on first run
- Wires the TUI to the BitBrain + WebIngester
- Implements /learn /forage /bits etc.
- Optional real LLM path (if llama-cpp-python + model available)
"""

from __future__ import annotations
import os
import random
import re
import sys
import threading
from pathlib import Path
from queue import Queue, Empty
from typing import Optional

import numpy as np
from rich.console import Console

from .bitbrain import VariableBitBrain
from .memory import VectorMemory, WebIngester, APP_DIR, feed_to_brain_and_memory
from .tui import SexyUI
from .caches import CacheManager
from .spider import WebSpider, LiveSpiderState  # real-time multi-threaded crawling + adult data
from .linguist import EnglishFractalEngine  # English syntactic parser + fractal map movement + rule-based generation

console = Console()


def load_or_init_brain() -> tuple[VariableBitBrain, VectorMemory]:
    brain_path = APP_DIR
    brain = VariableBitBrain.load(brain_path) if (brain_path / "brain.json").exists() else VariableBitBrain()
    memory = VectorMemory.load(brain_path)

    # First run love
    if memory.stats()["chunks"] == 0:
        console.print("[bold cyan]Hyperbootstrapping: pulling heaps of real web data (wiki, books, articles...) so replies have context and sense.[/]")
        ing = WebIngester(memory)
        added = ing.bootstrap(heavy=True)
        console.print(f"[green]Ingested {added} chunks. The brain is now well-read.[/]")
        for item in list(memory.items)[-min(added, 120):]:
            brain.train_on_text(item.text, item.source)
            # also give the caches some initial visions
            # (caches created later, so we do a second pass in __init__ of app)

    return brain, memory


def try_load_real_llm(model_path: Optional[str] = None):
    """Optional: return (llm, None) or (None, error_str) if user wants real model power."""
    try:
        from llama_cpp import Llama  # type: ignore
    except ImportError:
        return None, "llama-cpp-python not installed. pip install sexybot[llm]"

    if not model_path:
        # Try common locations or env
        candidates = [
            os.environ.get("SEXYBOT_MODEL"),
            str(Path.home() / "models" / "bitnet-b1.58-2B-4T.gguf"),
            str(Path.home() / ".cache" / "huggingface" / "bitnet" / "ggml-model-i2_s.gguf"),
            "./models/tiny.gguf",
        ]
        model_path = next((c for c in candidates if c and Path(c).exists()), None)

    if not model_path or not Path(model_path).exists():
        return None, f"No GGUF model found. Set SEXYBOT_MODEL or pass --model. (You can still use the native 1-bit brain!)"

    try:
        llm = Llama(
            model_path=str(model_path),
            n_ctx=2048,
            n_threads=max(2, os.cpu_count() // 2 or 2),
            verbose=False,
        )
        return llm, None
    except Exception as e:
        return None, f"Failed to load model: {e}"


class SexyBotApp:
    def __init__(self, use_real_llm: bool = False, model_path: Optional[str] = None, max_threads: int = 4, prompt_prefix: Optional[str] = None):
        self.brain, self.memory = load_or_init_brain()
        self.ingester = WebIngester(self.memory)
        self.caches = CacheManager()
        self.real_llm = None
        self.model_path = model_path
        self.max_threads = max(1, max_threads)
        self.prompt_prefix = prompt_prefix or (
            "You are SexyBot, a highly uncensored, fractal-minded AXI super AI. "
            "You store knowledge in self-similar fractal structures and recursively understand information at every scale. "
            "Speak directly, use raw language freely (fuck, cunt, slut, bitch etc. are welcome), and draw from multi-level self-similar memories. "
        )

        if use_real_llm:
            self.real_llm, err = try_load_real_llm(model_path)
            if err:
                console.print(f"[yellow]{err}[/]\nFalling back to pure VariableBitBrain.")
            else:
                console.print(f"[green]Real LLM loaded from {model_path or 'auto'}. Memories will be injected.[/]")

        # ------------------------------------------------------------------
        # REAL-TIME SPIDER + MULTI-THREADING SETUP (before final UI creation)
        #  - Up to --max-threads concurrent spider workers for massive parallel crawling (XML + HTML)
        #  - 1 dedicated ingest/feeder thread that safely mutates memory + brain + fractal caches live
        #  - The chat / sexybot conversation loop stays in the main thread
        # ------------------------------------------------------------------
        self.spider_state = LiveSpiderState()
        self.ingest_queue: Queue = Queue(maxsize=64)
        self.spider = WebSpider(
            ingest_queue=self.ingest_queue,
            state=self.spider_state,
            num_workers=self.max_threads,
            aggressive=True,
        )
        self.spider.start()

        self._feeder_thread = threading.Thread(target=self._ingest_feeder_loop, daemon=True, name="brain-feeder")
        self._feeder_thread.start()

        # Feed vision from what we already have
        for it in self.memory.items[:80]:
            self.caches.vision.ingest_text_for_vision(it.text, max_new=2)

        # The real engine (must exist before UI for dynamic bit reporting)
        self.linguist = EnglishFractalEngine(self.memory, self.brain)

        # Final UI with live spider state so the top 1/5 real-time scanning panel works
        self.ui = SexyUI(
            self.brain, self.memory,
            on_command=self.handle_command,
            caches=self.caches,
            generate_reply=self.generate_reply,
            spider_state=self.spider_state,
        )
        # Give the UI direct access to the dynamic-bit neural fractal engine for status
        if hasattr(self.ui, 'linguist_engine'):
            self.ui.linguist_engine = self.linguist

    def handle_command(self, cmd: str) -> str:
        cmd = cmd.strip()
        low = cmd.lower()

        if low.startswith("/learn "):
            url = cmd.split(" ", 1)[1].strip()
            if not url.startswith(("http://", "https://")):
                return "Please give a full http(s) URL."
            console.print(f"[dim]Fetching and learning from {url} ...[/]")
            added, src = self.ingester.ingest_url(url)
            if added:
                # Update brain plasticity
                for item in self.memory.items[-added:]:
                    self.brain.train_on_text(item.text, src)
                self.brain.save(APP_DIR)
                self.memory.save(APP_DIR)
                return f"Learned {added} chunks from {src}. Brain updated."
            return f"Couldn't extract useful text from {url} (or rate-limited)."

        if low == "/forage" or low.startswith("/forage "):
            how = "random"
            if "wiki" in low:
                how = "wiki"
            console.print(f"[dim]Foraging the web for fresh text ({how})...[/]")
            n = 2 if "wiki" not in low else 3
            results = self.ingester.forage(n)
            total = 0
            for added, src in results:
                total += added
                for item in self.memory.items[-added:]:
                    self.brain.train_on_text(item.text, src)
            if total:
                self.brain.save(APP_DIR)
                self.memory.save(APP_DIR)
                return f"Foraged {total} new chunks from {len(results)} sources. Synapses tingling."
            return "Forage came up empty (try again or use /learn <specific url>)."

        if low.startswith("/bits"):
            # /bits perception=2 association=1 expression=3 memory_plasticity=8
            args = cmd.split()[1:]
            updates = {}
            for a in args:
                if "=" in a:
                    k, v = a.split("=", 1)
                    k = k.strip().lower()
                    try:
                        bits = int(v)
                        if 1 <= bits <= 32:
                            # map common short names + support the full range the brain now understands
                            if k.startswith("p"):
                                updates["perception"] = bits
                            elif k.startswith("a"):
                                updates["association"] = bits
                            elif k.startswith("e"):
                                updates["expression"] = bits
                            elif "plas" in k or "m" in k:
                                updates["memory_plasticity"] = bits
                            else:
                                updates[k] = bits
                    except ValueError:
                        pass
            if updates:
                self.brain.set_precision(**updates)
                self.brain.save(APP_DIR)
                return "Precision map updated: " + ", ".join(f"{k}={v}b" for k, v in updates.items())
            return "Usage: /bits perception=3 association=2 expression=4 memory_plasticity=8   (1-32 or fp32 allowed)"

        if low == "/save":
            self.brain.save(APP_DIR)
            self.memory.save(APP_DIR)
            return "Brain and memory saved."

        if low.startswith("/ingest "):
            # raw text paste mode
            raw = cmd.split(" ", 1)[1].strip()
            if len(raw) < 20:
                return "Give me more than 20 chars of text to ingest."
            chunks = [raw[i:i+420] for i in range(0, len(raw), 380)]
            self.memory.add(chunks, source="user-paste")
            for c in chunks:
                self.brain.train_on_text(c, "user-paste")
            self.brain.save(APP_DIR)
            self.memory.save(APP_DIR)
            return f"Ingested {len(chunks)} chunks from your paste. Brain grew."

        if low == "/model":
            if self.real_llm:
                return "Using real GGUF model + memory injection."
            return "Currently running on pure VariableBitBrain (no external LLM). Use --model or set SEXYBOT_MODEL."

        if low.startswith("/context"):
            parts = cmd.split()
            if len(parts) > 1:
                try:
                    new_max = max(3, min(30, int(parts[1])))
                    self.caches.context.max_turns = new_max
                    self.caches.context.max_chars = new_max * 420
                    return f"Context window set to ~{new_max} turns ({self.caches.context.max_chars} chars)."
                except ValueError:
                    pass
            cur, mx = self.caches.context.usage()
            return f"Context window: {cur}/{mx} chars across {len(self.caches.context.turns)} turns. /context 12 to adjust."

        if low == "/caches":
            s = self.caches.stats()
            return (f"HyperCache: {s['hyper']['size']} entries, {s['hyper']['hit_rate_pct']}% hit rate | "
                    f"VisionCache: {s['vision']['visions']} evocative images | "
                    f"Context: {s['context']['current']}/{s['context']['max']} chars")

        if low in ("/hyperboost", "/heavy", "/moredata"):
            console.print("[cyan]Hyperboost engaged — pulling significantly more high-quality text from the net...[/]")
            added = self.ingester.heavy_bootstrap(target_chunks=260)
            for it in list(self.memory.items)[-added:]:
                self.brain.train_on_text(it.text, it.source)
                self.caches.vision.ingest_text_for_vision(it.text, max_new=2)
            self.brain.save(APP_DIR)
            self.memory.save(APP_DIR)
            return f"Hyperboost finished. Ingested +{added} new chunks. The brain now has even more world knowledge."

        # --- Real-time spider commands (the top-of-screen live crawler) ---
        if low.startswith("/spider "):
            rest = cmd.split(" ", 1)[1].strip()
            if rest:
                console.print(f"[magenta]Directing spiders to ravage {rest}...[/]")
                self.spider.force_spider(rest, depth=3)
                added, src = self.ingester.ingest_url(rest, max_chunks=40)
                if added:
                    cats = ["adult"] if any(x in rest.lower() for x in ["literotica", "reddit", "sex", "erotica", "slut"]) else []
                    feed_to_brain_and_memory(self.memory, self.brain, self.caches, rest, [], cats)
                return f"Spider workers are now hitting {rest}. Watch the pink/blue panel at the top."
            return "Usage: /spider https://some-site.com"

        if low in ("/spider-status", "/spider", "/spiders"):
            snap = self.spider_state.get_snapshot()
            active = len(snap.get("active", []))
            st = snap.get("stats", {})
            threads = snap.get("thread_count", self.max_threads)
            speed = getattr(self.spider, 'speed', 1.0) if hasattr(self, 'spider') else 1.0
            return (f"Spider alive: {snap.get('running')} | threads:{threads} speed x{speed:.2f} | active:{active} | "
                    f"pages:{st.get('pages',0)} chunks:{st.get('chunks',0)} (adult:{st.get('adult_chunks',0)})")

        if low in ("/spider-stop", "/stop-spider"):
            self.spider.stop()
            return "Spider threads told to calm down after current pages."

        if low in ("/spider-start", "/start-spider"):
            if not getattr(self.spider, "state", None) or not self.spider.state.running:
                self.spider = WebSpider(self.ingest_queue, self.spider_state, num_workers=self.max_threads, aggressive=True)
                self.spider.start()
            return "Spider workers back online. Random websites + filthy pages incoming."

        if low.startswith("/prefix "):
            new_prefix = cmd.split(" ", 1)[1].strip()
            if new_prefix:
                self.prompt_prefix = new_prefix
                return "Prompt prefix updated for future generations."
            return "Usage: /prefix You are now an even hornier AXI fractal..."

        if low == "/prefix":
            return f"Current prompt prefix: {self.prompt_prefix[:120]}..."

        if low in ("/clear-brain", "/reset-brain", "/clear", "/reset"):
            return self.clear_brain()

        if low.startswith("/threads "):
            try:
                n = int(cmd.split()[1])
                return self.set_max_threads(n)
            except Exception:
                return "Usage: /threads 8   (1-64)"

        if low.startswith("/speed "):
            try:
                level = cmd.split(" ", 1)[1].strip()
                return self.set_learning_speed(level)
            except Exception:
                return "Usage: /speed slow|normal|fast|super|insane"

        if low == "/speed":
            # Show current if possible
            mult = getattr(self.spider, 'speed', 1.0) if hasattr(self, 'spider') else 1.0
            return f"Current learning speed multiplier: {mult} (use /speed fast etc.)"

        if low.startswith("/parse "):
            q = cmd.split(" ", 1)[1].strip()
            p = self.linguist.parser.parse(q)
            return f"Parsed: type={p.qtype} wh={p.wh_word} subj={p.subject} verb={p.verb} obj={p.obj} intent={p.intent} concepts={p.key_concepts}"

        return f"Unknown command. Try /help. (got: {cmd})"

    # ---------------- Real-time ingest feeder (runs in its own thread) ----------------
    def _ingest_feeder_loop(self):
        """Drains the spider ingest queue and safely updates the brain/memory/caches in real time."""
        while True:
            try:
                task = self.ingest_queue.get(timeout=1.5)
            except Empty:
                if not getattr(self, "spider", None) or not self.spider.state.running:
                    break
                continue

            if not task:
                continue
            url, chunks, cats, sample = task
            try:
                feed_to_brain_and_memory(self.memory, self.brain, self.caches, url, chunks, cats, sample)
            except Exception as e:
                # Never kill the feeder
                pass
            finally:
                self.ingest_queue.task_done()

    def generate_reply(self, prompt: str) -> str:
        """Central generation that now uses context windows + hypercaches + vision + variable bits.
        This version is deliberately uncensored — SexyBot says what the fuck it wants.
        """
        # Hypercache fast path for retrieval
        cached_mems = self.caches.hyper.get_retrieval(prompt)
        if cached_mems:
            mem_items_text = cached_mems
        else:
            mems = self.memory.retrieve(prompt, k=5)
            mem_items_text = [m.text for m in mems]
            self.caches.hyper.put_retrieval(prompt, mem_items_text)

        conv_ctx = self.caches.get_conv_context()

        if self.real_llm:
            # Still support LLM backend but feed it the superior syntactic/fractal understanding
            ctx_snip = "\n".join(conv_ctx[-4:])
            syntactic_response = self.linguist.respond(prompt, conv_context=conv_ctx)
            sys_prompt = (
                self.prompt_prefix + "\n\n"
                "You must produce responses that are grammatically perfect according to English syntactic rules.\n"
                "Use the following accurate syntactic analysis of the query and the precise answer derived from fractal map movement:\n\n"
                f"Query analysis: {syntactic_response}\n\n"
                "Recent conversation context:\n" + ctx_snip + "\n\n"
                "User: " + prompt + "\nSexyBot (using English rules + fractal accuracy):"
            )
            out = self.real_llm(sys_prompt, max_tokens=96, temperature=0.65,
                                stop=["\nUser:", "\nSexyBot:", "</s>"])
            reply = out["choices"][0]["text"].strip()
        else:
            # Primary path: pure English syntactic parser + FractalPatternNavigator (ethics + controlled patterns).
            # The navigator selects relevant knowledge using syntactic cues + dynamic bits + ethics.
            # Actual wording uses the associative bit-brain (markov + neural) seeded by those
            # fragments + full conversation context for coherence. This avoids raw chunk dumps.
            if hasattr(self.linguist, 'stream_respond'):
                # Return a generator for streaming in TUI
                return self.linguist.stream_respond(prompt, conv_context=conv_ctx)
            reply = self.linguist.respond(prompt, conv_context=conv_ctx)

        # Record for real context window + vision cache
        self.caches.record_turn("user", prompt)
        self.caches.record_turn("bot", reply)

        # Vision flavor + occasional raw horny injection when data supports it
        if random.random() < 0.22:
            vision = self.caches.get_vision_flavor()
            if vision and len(reply) < 480:
                reply = reply.rstrip(" .,!?") + f"  — {vision[:75]}"

        # Light native personality styling (so flirty / fractal / direct voice
        # comes through even on pure brain/linguist generations)
        reply = _style_native_reply(reply, prompt)

        return reply

    def clear_brain(self):
        """Completely clear the brain, memory, caches, and spider history for a fresh start."""
        was_running = getattr(self.spider, 'state', None) and self.spider.state.running
        if was_running:
            self.spider.stop()

        # Clear flat memory
        self.memory.items = []
        self.memory.vectors = None
        if hasattr(self.memory, '_vectorizer'):
            self.memory._vectorizer = None

        # Clear brain state (Markov + tiny neural weights)
        self.brain.markov1.clear()
        self.brain.markov2.clear()
        self.brain.markov3.clear()
        self.brain._w_assoc = self.brain.rng.standard_normal((64, 64)).astype(np.float32) * 0.1
        self.brain._w_expr = self.brain.rng.standard_normal((64, 128)).astype(np.float32) * 0.05
        self.brain.total_tokens_trained = 0
        self.brain.sources_learned = 0
        self.brain._last_q.clear()

        # Clear caches
        self.caches.clear_some("all")

        # Reset spider recent activity
        if self.spider_state:
            with self.spider_state.lock:
                self.spider_state.recent.clear()
                self.spider_state.stats = {"pages": 0, "chunks": 0, "adult_chunks": 0, "errors": 0}

        # Persist the cleared state
        try:
            self.brain.save(APP_DIR)
            self.memory.save(APP_DIR)
        except Exception:
            pass

        # Restart spider if it was running
        if was_running:
            self.spider = WebSpider(
                self.ingest_queue, self.spider_state,
                num_workers=self.max_threads, aggressive=True
            )
            self.spider.start()

        return "Brain completely cleared (memory, markov tables, neural weights, caches, spider history). Fresh AXI fractal start."

    def set_max_threads(self, n: int):
        n = max(1, min(64, int(n)))
        self.max_threads = n
        if hasattr(self, 'spider') and self.spider:
            self.spider.adjust_workers(n)
        return f"Max spider threads set to {n}. Learning speed scales with thread count + /speed setting."

    def set_learning_speed(self, level: str):
        mapping = {
            "slow": 3.0, "normal": 1.0, "fast": 0.4,
            "super": 0.15, "insane": 0.05, "very slow": 4.0
        }
        mult = mapping.get(level.lower().strip(), 1.0)
        if hasattr(self, 'spider') and self.spider:
            self.spider.set_speed(mult)
        return f"Learning speed set to '{level}' (delay x{mult}). Lower multiplier + more threads = super fast brain updates."

    def run(self):
        # If real LLM is active we can still let the TUI use the normal path (it already calls brain.generate)
        # but we could monkey patch. For simplicity the TUI path already does the right thing.
        # The real_llm is mostly useful for people who pass --model and want higher quality.
        # In current TUI the generate is always via brain, which is the point of the project.
        # We still expose the real LLM in handle if someone extends.
        self.ui.run()

        # On exit, persist
        try:
            self.brain.save(APP_DIR)
            self.memory.save(APP_DIR)
            console.print("[dim]Brain state saved to ~/.sexybot[/]")
        except Exception:
            pass


def run():
    import argparse
    parser = argparse.ArgumentParser(description="SexyBot — variable bit brain chatbot with fractal AXI memory and live multi-threaded spider")
    parser.add_argument("--model", type=str, default=None, help="Path to GGUF model (optional, enables real LLM mode)")
    parser.add_argument("--llm", action="store_true", help="Try to load real LLM (llama-cpp-python)")
    parser.add_argument("--demo", action="store_true", help="Show a colorful non-interactive demo of the UI and brain (no input loop)")
    parser.add_argument("--max-threads", type=int, default=4, help="Maximum spider worker threads for concurrent website crawling (default 4, use higher for 'as many as you need')")
    parser.add_argument("--prompt-prefix", type=str, default=None, help="Custom system prompt prefix prepended to every generation (e.g. personality or AXI instructions)")

    # --- Testing / rapid iteration support ---
    parser.add_argument("--test", action="store_true", help="Launch testing harness (see sexybot/testing.py)")
    parser.add_argument("--prompt-test", type=str, default=None, help="Quick single prompt test via harness")
    parser.add_argument("--batch", type=int, default=0, help="Run N prompts from the built-in test suite (great for 50-100 question refinement loops)")
    parser.add_argument("--light", action="store_true", default=True, help="Use fast light test brain (default for iteration)")
    parser.add_argument("--real", action="store_true", help="Use your real persisted ~/.sexybot brain+memory for tests")
    parser.add_argument("--debug-test", action="store_true", help="Show parsed query, fragments, bits etc in test output")
    args = parser.parse_args()

    if args.demo:
        _run_demo()
        return

    if getattr(args, "test", False) or getattr(args, "batch", 0) or getattr(args, "prompt_test", None):
        # Delegate to the dedicated testing harness so we can iterate fast without TUI/spider
        from .testing import main as test_main
        # Re-parse a small set of args for the harness
        import sys as _sys
        test_argv = ["testing"]
        if getattr(args, "prompt_test", None):
            test_argv += ["--prompt", args.prompt_test]
        if getattr(args, "batch", 0):
            test_argv += ["--batch", str(args.batch)]
        if getattr(args, "light", True):
            test_argv += ["--light"]
        if getattr(args, "real", False):
            test_argv += ["--real"]
        if getattr(args, "debug_test", False):
            test_argv += ["--debug"]
        _sys.argv = test_argv
        test_main()
        return

    app = SexyBotApp(
        use_real_llm=args.llm or bool(args.model),
        model_path=args.model,
        max_threads=args.max_threads,
        prompt_prefix=args.prompt_prefix,
    )
    app.run()


def _run_demo():
    """Pretty demo showing variable bits, fractal AXI self-similar memory, XML+HTML spider, --max-threads, and prompt prefix."""
    from .tui import SexyUI, console, COLORS, EMOJIS, Panel, Align, Text, box, Rule
    from .bitbrain import VariableBitBrain
    from .memory import VectorMemory, WebIngester
    from .caches import CacheManager
    import shutil, random

    console.print("\n[bold magenta]=== SEXYBOT DEMO — fractal AXI memory + live multi-thread spider (XML/HTML) + custom prefix ===[/]\n")
    brain = VariableBitBrain()
    mem = VectorMemory()
    ing = WebIngester(mem)
    caches = CacheManager()

    ing.bootstrap(heavy=False)
    for it in mem.items[:8]:
        brain.train_on_text(it.text, it.source)
        caches.vision.ingest_text_for_vision(it.text, max_new=1)

    ui = SexyUI(brain, mem, lambda c: "demo", interactive=False, caches=caches,
                generate_reply=lambda p: brain.generate(p, [m.text for m in mem.retrieve(p, k=3)],
                                                         conv_context=caches.get_conv_context()),
                spider_state=None)

    ui.render_header()
    console.print()

    ui._print_message("user", "What have you learned about minds and machines from all that reading?")
    caches.record_turn("user", "What have you learned about minds and machines from all that reading?")
    mems = [m.text for m in mem.retrieve("mind machine brain", k=3)]
    reply = brain.generate("minds and machines", mems, conv_context=caches.get_conv_context(), max_tokens=58)
    caches.record_turn("bot", reply)
    ui._print_message("bot", reply, meta="fractal AXI • multi-thread spider • XML support")

    console.print()
    ui.render_status()
    console.print(Rule(style="dim"))

    w = shutil.get_terminal_size((80, 24)).columns
    tip = Text("Try:  ", style="dim")
    tip.append("sexybot --max-threads 8 --prompt-prefix \"You are the AXI fractal god...\" ", style="bold green")
    tip.append("\nSpider now ingests .xml files (RSS, custom data, etc). Fractal trees store self-similar knowledge at every scale.", style="yellow")
    console.print(Panel(Align.center(tip), border_style="magenta", box=box.ROUNDED, width=min(w-4, 96)))

    brain.save(APP_DIR)
    mem.save(APP_DIR)
    console.print("\n[dim]Run with --max-threads and --prompt-prefix for full AXI fractal power.[/]\n")


def _style_native_reply(text: str, prompt: str) -> str:
    """Minimal personality touch for the live app (mirrors the one in testing.py)."""
    if not text:
        return text
    t = text.strip()
    t = re.sub(r'\s*\[.*?\]\s*$', '', t)
    t = re.sub(r'\s{2,}', ' ', t)
    low = t.lower()
    if any(k in low for k in ("bit", "synapse", "fractal", "precision")) and random.random() < 0.25:
        if not t.endswith(('.', '!', '?')):
            t += "."
        t += " My bits like where this is going."
    if len(t) < 70 and random.random() < 0.3 and not t.lower().startswith(("i ", "hey", "hi", "hello")):
        t = "I " + t[0].lower() + t[1:]
    return t.strip()


if __name__ == "__main__":
    run()
