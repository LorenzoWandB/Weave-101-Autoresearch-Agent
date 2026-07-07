# Weave 101 Autoresearch Agent

This repo is the code companion for a Weave 101 video series. It starts with a working Claude + Tavily research agent, then adds W&B Weave one step at a time so the diff stays easy to follow.

The agent has a plain research loop:

```text
question -> plan searches -> search -> read evidence -> reason about gaps -> answer -> check citations
```

## Course branches

| Branch | What it shows |
| --- | --- |
| `start` | The agent before Weave is added. Start here if you are coding along. |
| `step/1-weave-ops` | Adds `weave.init(...)` and `@weave.op()` tracing around the agent loop. |
| `step/2-agent-spans` | Adds Agents UI tracing: conversations, turns, LLM spans, and tool spans. |
| `step/3-signals` | Reserved for tags, ratings, and signal monitoring. |
| `main` | The published baseline branch, matching `start`. |

## Start from the baseline

```bash
git clone https://github.com/YOUR-USER/Weave-101-Autoresearch-Agent.git
cd Weave-101-Autoresearch-Agent
git checkout start
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp .env.example .env
```

Add your keys to `.env`:

```bash
ANTHROPIC_API_KEY=your-anthropic-api-key
TAVILY_API_KEY=your-tavily-api-key
```

## Run the agent

```bash
research-agent "What should developers know about tracing AI agents?"
```

For the full structured report:

```bash
research-agent --json "What should developers know about tracing AI agents?"
```

## Jump to episode 1

```bash
git checkout step/1-weave-ops
python -m pip install -e .
```

Episode 1 adds Weave tracing without changing the research loop. That is the lesson: first make the agent work, then make its behavior visible.

## Jump to episode 2

```bash
git checkout step/2-agent-spans
python -m pip install -e .
```

Episode 2 keeps the Episode 1 trace tree and adds the Agents UI view. Run the same agent with `--agent-ui`:

```bash
research-agent --agent-ui "What should developers know about tracing AI agents?"
```

In Weave, open the Agents tab. You should see one agent, one conversation for the run, one turn for the question, Claude calls as LLM spans, and Tavily calls as tool spans.
