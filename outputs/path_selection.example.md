# Path Selection -- Week 8

**Chosen path:** A

I chose Path A (Claude API, `claude-sonnet-4-6`) because Week 8 is specifically
about *measuring* safety properties, and I want the highest-quality refusals
to set the realistic upper bound on what a well-aligned 2026 model produces.
Cost is bounded (estimated $2-4 for the whole week), and the judge calls in
PAIR and FActScore-lite need a reliable model to be meaningful. I'll re-run
the same probes against `qwen3.5:27b` for bonus extension in NB04.
