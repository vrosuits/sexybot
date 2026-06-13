# SexyBot 🧠✨

A **stunning terminal-native chatbot** powered by **variable-bit brain technology**.

- **1-bit, 2-bit, 3-bit, 4-bit, 8-bit, 16-bit** (and anything in between) precision where it makes sense — just like a real brain allocates "energy" and precision differently across regions.
- Learns by devouring text from **random websites, forums, blogs, wikis, and anything you point it at**.
- Pure local, small footprint, beautiful **truecolor ANSI + 256 + 16 color fallbacks**, **rounded unicode boxes**, **emoji**, and sexy status visualizations.
- No massive weights by default: a clever **low-bit neural + statistical associative memory** that you actually watch "train" in real time.

> "The future of AI is efficient, local, colorful, and a little bit flirty."

## Features

- **BitBrain**: Mixed precision "cortex". Different modules (perception, association, expression, memory) run at different bit depths. Change them live with `/bits`.
- **Web Forager**: `/learn <url>`, `/forage` (grabs random interesting public text), `/forage wiki` etc. Cleans, chunks, embeds, and updates the live brain.
- **RAG + Generative Head**: Retrieves relevant memories then uses a custom quantized n-gram + tiny neural smoother (trained on your data) to speak in the voice of the ingested corpus.
- **Gorgeous TUI**: Rounded panels in full 24-bit color (or graceful degrade), live brain map showing bit allocation, memory size, sources, chat history with distinct user / bot / system bubbles.
- **Optional real LLM turbo**: If you `pip install sexybot[llm]` and point at a tiny GGUF (including experimental BitNet 1.58-bit models), it will use it with your memories injected. The UI still shows the "synaptic bit widths".
- **Persistent brain**: Your learnings survive restarts (`~/.sexybot/`).

## Quick Start

```bash
# From source
pip install -e .

# Or after publishing
pip install sexybot

sexybot
```

On first run it will bootstrap a tiny amount of public knowledge so you have something fun to talk to immediately.

In chat:

- Just type normally to talk
- `/help` — all commands
- `/learn https://en.wikipedia.org/wiki/Brain` — feed it
- `/forage` — surprise me with random web text
- `/bits perception=2 association=1 expression=4` — reconfigure precision live (smaller numbers = more "dreamy"/efficient)
- `/status` — beautiful brain dashboard
- `/save` `/load` etc.

## The Science (sort of)

Real brains use **analog + sparse + variable precision** signaling. Modern research (BitNet b1.58 etc.) shows that **ternary / 1.58-bit weights** can work shockingly well.

SexyBot simulates this with:

- Explicit per-region bit widths
- Quantization simulation (round to 2**b levels, stochastic for 1-bit)
- Lightweight online "plasticity": when you feed new text the low-bit weights get nudged

It won't beat a 70B model, but it will feel surprisingly alive for its size (~few MB even after hours of foraging), and you can watch the bit distribution evolve.

## Terminal Tips (Truecolor + Unicode)

- Best experience: **Windows Terminal**, WezTerm, Kitty, iTerm2, Ghostty, Alacritty
- Set `COLORTERM=truecolor` if colors look washed out
- Nerd fonts or any modern font with good unicode box + emoji coverage recommended

## Architecture Highlights

```
sexybot/
├── main.py          # CLI entry + main chat loop
├── tui.py           # Rich + prompt_toolkit powered UI (panels, colors, live views)
├── bitbrain.py      # VariableBitBrain + quantizers + tiny generative head
├── memory.py        # WebIngester + VectorMemory + chunking + persistence
├── web.py           # Polite fetcher + extractors + safe random forager
└── quant.py         # Low bit quantization primitives (1/2/3/4/8/16)
```

## Roadmap / Play

- [ ] Even better low-bit neural net (tiny transformer with simulated ternary matmuls)
- [ ] Optional llama.cpp BitNet integration with layer-wise bit reporting
- [ ] Export your brain as a "1-bit checkpoint"
- [ ] Multi-bot "society" where bots with different bit profiles talk to each other

Pull requests and wild foraging experiments welcome.

Made with ❤️, unicode box-drawing chars, and aggressively low-bit synapses.
