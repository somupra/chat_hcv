"""
HCV RAG Chat — PageIndex-based question answering over H.C. Verma's Concepts of Physics.

Pipeline per query:
  1. LLM tree search   [NETWORK] → selects relevant node_ids from the indexed structure
  2. PDF page extract  [DISK]    → pulls raw text for those pages
  3. LLM answer        [NETWORK] → generates a grounded response (streamed live)

Follow-up queries (e.g. "solve that question") skip steps 1 & 2 and reuse cached context.
Repeated identical queries skip step 1 via an in-memory cache.
"""

import json
import os
import sys
import argparse
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.rule import Rule
from rich import box
from rich.markup import escape

from pageindex.utils import set_default_backend, ChatGPT_API, ChatGPT_API_stream, extract_json
import PyPDF2


# ── Defaults ─────────────────────────────────────────────────────────────────

DEFAULT_STRUCTURE = os.path.join(os.path.dirname(__file__), "results", "hcv_1_p100_structure.json")
DEFAULT_PDF       = os.path.join(os.path.dirname(__file__), "hcv_1_p100.pdf")
DEFAULT_MODEL     = "gemini-2.5-flash"
DEFAULT_BACKEND   = "auto"

console = Console()


# ── Profiler ──────────────────────────────────────────────────────────────────

@dataclass
class StepRecord:
    name:       str
    duration:   float       # seconds
    network:    bool        # True if this step made an external API call
    detail:     str = ""    # one-line detail to show in the table
    chars_in:   Optional[int] = None   # prompt size (network steps)
    chars_out:  Optional[int] = None   # response size (network steps)
    extra:      dict = field(default_factory=dict)
    skipped:    bool = False   # True if this step was skipped (follow-up / cache hit)
    cached:     bool = False   # True if this step was a cache hit


@dataclass
class QueryProfile:
    query:   str
    steps:   list = field(default_factory=list)
    t_start: float = field(default_factory=time.perf_counter)

    def record(self, step: StepRecord):
        self.steps.append(step)

    @property
    def total(self) -> float:
        return sum(s.duration for s in self.steps)


@contextmanager
def timed_step(profile: QueryProfile, name: str, network: bool, detail: str = "",
               chars_in: int = None):
    """Context manager that times a block and appends a StepRecord."""
    t0 = time.perf_counter()
    result_holder = {}
    try:
        yield result_holder
    finally:
        elapsed = time.perf_counter() - t0
        profile.record(StepRecord(
            name=name,
            duration=elapsed,
            network=network,
            detail=detail,
            chars_in=chars_in,
            chars_out=result_holder.get("chars_out"),
            extra=result_holder.get("extra", {}),
        ))


def _add_skipped_step(profile: QueryProfile, name: str, reason: str, cached: bool = False):
    """Record a step that was skipped (follow-up reuse or cache hit)."""
    profile.record(StepRecord(
        name=name,
        duration=0.0,
        network=True,
        detail=reason,
        skipped=True,
        cached=cached,
    ))


def render_profile(profile: QueryProfile):
    """Print a rich profiling table for a completed query."""
    table = Table(
        title=f"[bold cyan]Pipeline Profile[/bold cyan]",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold white on dark_blue",
        border_style="bright_black",
        expand=False,
        min_width=72,
    )

    table.add_column("#",           style="dim",            width=3,  justify="right")
    table.add_column("Step",        style="bold",           width=22)
    table.add_column("Type",        justify="center",       width=9)
    table.add_column("Time",        justify="right",        width=8)
    table.add_column("% total",     justify="right",        width=8)
    table.add_column("Detail",      style="dim",            min_width=18)

    total = profile.total or 0.001

    for i, s in enumerate(profile.steps, 1):
        pct    = s.duration / total * 100
        t_str  = f"{s.duration:.2f}s"
        p_str  = f"{pct:.1f}%"

        if s.skipped:
            badge = "⚡ CACHE" if s.cached else "⚡ SKIP"
            type_cell = Text(badge, style="bold yellow")
            step_cell = Text(s.name, style="dim")
            t_cell    = Text("0.00s", style="dim")
            p_cell    = Text("—", style="dim")
            table.add_row(str(i), step_cell, type_cell, t_cell, p_cell, escape(s.detail))
            continue

        # colour the time cell by relative cost
        if pct >= 50:
            t_style = "bold red"
        elif pct >= 25:
            t_style = "yellow"
        else:
            t_style = "green"

        if s.network:
            type_cell = Text("🌐 NET", style="bold magenta")
            step_cell = Text(s.name, style="bold magenta")
        else:
            type_cell = Text("💾 DISK", style="blue")
            step_cell = Text(s.name, style="bold blue")

        detail_parts = [s.detail] if s.detail else []
        if s.chars_in  is not None: detail_parts.append(f"in={s.chars_in:,}ch")
        if s.chars_out is not None: detail_parts.append(f"out={s.chars_out:,}ch")
        for k, v in s.extra.items():
            detail_parts.append(f"{k}={v}")
        detail_str = "  ".join(detail_parts)

        table.add_row(
            str(i),
            step_cell,
            type_cell,
            Text(t_str, style=t_style),
            Text(p_str, style="dim"),
            escape(detail_str),
        )

    # totals row
    table.add_section()
    table.add_row(
        "",
        Text("TOTAL", style="bold white"),
        "",
        Text(f"{total:.2f}s", style="bold white"),
        Text("100%",   style="bold white"),
        "",
    )

    console.print()
    console.print(table)

    # network breakdown (only count non-skipped network steps)
    net_steps = [s for s in profile.steps if s.network and not s.skipped]
    if net_steps:
        net_total = sum(s.duration for s in net_steps)
        disk_total = total - net_total
        console.print(
            f"  [magenta]🌐 Network[/magenta] [bold]{net_total:.2f}s[/bold] "
            f"({net_total/total*100:.1f}%)   "
            f"[blue]💾 Disk/CPU[/blue] [bold]{disk_total:.2f}s[/bold] "
            f"({disk_total/total*100:.1f}%)"
        )
    console.print()


# ── Conversation Memory ────────────────────────────────────────────────────────

@dataclass
class ConversationMemory:
    messages:      list = field(default_factory=list)  # OpenAI-style [{role, content}]
    last_query:    str  = ""
    last_answer:   str  = ""
    last_node_ids: list = field(default_factory=list)
    last_context:  str  = ""

    def push(self, query: str, answer: str):
        """Append a completed turn to the message history."""
        self.messages.append({"role": "user",      "content": query})
        self.messages.append({"role": "assistant",  "content": answer})
        self.last_query  = query
        self.last_answer = answer

    def window(self, max_turns: int = 6) -> list:
        """Return the last N turns to avoid unbounded context growth."""
        return self.messages[-(max_turns * 2):]


# ── Follow-up detection ────────────────────────────────────────────────────────

_FOLLOWUP_PATTERNS = [
    "solution of", "solve that", "answer to that", "that question",
    "you just asked", "previous question", "same question",
    "above question", "those questions", "that exercise",
    "give me the answer", "now solve",
]


def is_followup(query: str, memory: ConversationMemory) -> bool:
    if not memory.last_answer:
        return False
    q = query.lower()
    return any(p in q for p in _FOLLOWUP_PATTERNS)


# ── Tree search cache ──────────────────────────────────────────────────────────

_search_cache: dict = {}  # query_str → node_ids


# ── Core helpers ──────────────────────────────────────────────────────────────

def load_structure(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_search_index(structure: dict) -> list:
    def _flatten(nodes):
        out = []
        for n in nodes:
            out.append({
                "node_id": n["node_id"],
                "title":   n["title"],
                "pages":   f"{n.get('start_index')}-{n.get('end_index')}",
                "summary": (n.get("summary") or n.get("prefix_summary") or "")[:400],
            })
            if n.get("nodes"):
                out.extend(_flatten(n["nodes"]))
        return out
    return _flatten(structure["structure"])


def find_node(structure: dict, node_id: str):
    def _search(nodes):
        for n in nodes:
            if n["node_id"] == node_id:
                return n
            if n.get("nodes"):
                found = _search(n["nodes"])
                if found:
                    return found
        return None
    return _search(structure["structure"])


def extract_pages(pdf_path: str, start: int, end: int) -> str:
    reader = PyPDF2.PdfReader(pdf_path)
    total  = len(reader.pages)
    text   = ""
    for i in range(max(0, start - 1), min(end, total)):
        text += f"\n--- Page {i + 1} ---\n" + (reader.pages[i].extract_text() or "")
    return text


# ── RAG steps ─────────────────────────────────────────────────────────────────

def tree_search(query: str, index: list, model: str, profile: QueryProfile,
                memory: ConversationMemory = None):
    cache_key = query.strip().lower()

    # Cache hit — skip the LLM call entirely
    if cache_key in _search_cache:
        ids = _search_cache[cache_key]
        _add_skipped_step(profile, "Tree Search (LLM)", f"cache hit → {len(ids)} nodes", cached=True)
        return ids, ""

    history_block = ""
    if memory and memory.last_query:
        history_block = (
            f"Previous exchange:\n"
            f"  Q: {memory.last_query}\n"
            f"  A: {memory.last_answer[:300]}{'...' if len(memory.last_answer) > 300 else ''}\n\n"
        )

    prompt = (
        f"{history_block}"
        "You are given a user query and the indexed structure of a physics textbook\n"
        "(H.C. Verma — Concepts of Physics). Each node has an id, title, page range, and summary.\n\n"
        f"Query: {query}\n\n"
        f"Textbook index:\n{json.dumps(index, indent=2)}\n\n"
        "Instructions:\n"
        "- Identify every node likely to contain content relevant to the query.\n"
        "- For 'find a question / find questions' queries, prioritise nodes titled\n"
        "  'Objective I', 'Objective II', 'Exercises', 'Questions for Short Answer'.\n"
        "- For conceptual queries, prioritise the theory/content nodes.\n"
        "- Include parent nodes only if the query spans the whole chapter.\n\n"
        "Reply strictly in JSON — no extra text:\n"
        '{\n  "thinking": "<brief reasoning>",\n  "node_ids": ["0012", "0015", ...]\n}'
    )

    chat_history = memory.window() if memory else None

    with timed_step(profile, "Tree Search (LLM)", network=True,
                    chars_in=len(prompt)) as r:
        raw    = ChatGPT_API(model=model, prompt=prompt, chat_history=chat_history)
        result = extract_json(raw)
        ids    = result.get("node_ids", [])
        r["chars_out"] = len(raw)
        r["extra"]     = {"nodes_found": len(ids)}

    if not ids:
        console.print("[yellow]  ⚠ tree search returned no nodes[/yellow]")
    else:
        _search_cache[cache_key] = ids

    return ids, result.get("thinking", "")


def retrieve_pages(node_ids: list, structure: dict, pdf_path: str,
                   profile: QueryProfile) -> str:
    context = ""
    for nid in node_ids:
        node = find_node(structure, nid)
        if not node:
            console.print(f"[yellow]  ⚠ node {nid} not found in structure[/yellow]")
            continue
        start, end = node.get("start_index"), node.get("end_index")
        page_count = (end or 0) - (start or 0) + 1

        with timed_step(profile, f"PDF extract [{nid}]", network=False,
                        detail=f"{node['title'][:30]}  p{start}–{end}") as r:
            text = extract_pages(pdf_path, start, end)
            r["chars_out"] = len(text)
            r["extra"]     = {"pages": page_count}

        context += f"\n\n{'─'*50}\n{node['title']}  (pages {start}–{end})\n{'─'*50}\n{text}"
    return context


def generate_answer(query: str, context: str, model: str, profile: QueryProfile,
                    memory: ConversationMemory = None) -> str:
    prompt = (
        "You are a helpful physics tutor for H.C. Verma's Concepts of Physics.\n"
        "Answer the user's query using ONLY the provided textbook content below.\n\n"
        f"User query: {query}\n\n"
        f"Textbook content:\n{context}\n\n"
        "Guidelines:\n"
        "- If asked to 'find questions', list the relevant questions verbatim from the\n"
        "  content, including their numbering as they appear in the book.\n"
        "- If asked a conceptual question, explain clearly using the content.\n"
        "- If the content doesn't cover the query, say so honestly.\n"
        "- Keep the answer well-structured and concise."
    )

    chat_history = memory.window() if memory else None
    answer_parts = []
    t0 = time.perf_counter()
    ttft = None

    console.print("\n[bold green]Assistant:[/bold green] ", end="")
    try:
        for chunk in ChatGPT_API_stream(model=model, prompt=prompt, chat_history=chat_history):
            if ttft is None:
                ttft = time.perf_counter() - t0
            console.print(chunk, end="")
            answer_parts.append(chunk)
    finally:
        console.print()  # newline after streaming

    elapsed = time.perf_counter() - t0
    answer = "".join(answer_parts)

    ttft_str = f"{ttft:.2f}s" if ttft is not None else "n/a"
    profile.record(StepRecord(
        name="Answer Gen (LLM)",
        duration=elapsed,
        network=True,
        detail=f"TTFT={ttft_str}",
        chars_in=len(prompt),
        chars_out=len(answer),
    ))

    return answer


# ── Main chat loop ────────────────────────────────────────────────────────────

def chat(model: str, backend: str, structure_path: str, pdf_path: str):
    set_default_backend(backend)

    with timed_step(QueryProfile(query="startup"), "Load structure", network=False) as _:
        structure = load_structure(structure_path)
        index     = build_search_index(structure)

    doc_name = structure.get("doc_name", "document")
    memory   = ConversationMemory()

    console.print()
    console.print(Panel(
        f"[bold cyan]HCV RAG Chat[/bold cyan]\n"
        f"[dim]doc:[/dim] {doc_name}   "
        f"[dim]model:[/dim] [green]{model}[/green]   "
        f"[dim]sections:[/dim] {len(index)}\n"
        f"[dim]Type [bold]quit[/bold] to exit[/dim]",
        border_style="cyan",
        expand=False,
    ))
    console.print()

    while True:
        try:
            query = console.input("[bold cyan]You:[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye![/dim]")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            console.print("[dim]Bye![/dim]")
            break

        profile = QueryProfile(query=query)

        console.print(Rule(style="bright_black"))

        followup = is_followup(query, memory)

        if followup:
            # ── Follow-up path: reuse cached context
            console.print("[yellow][⚡ FOLLOW-UP] Reusing previous search and pages…[/yellow]")
            _add_skipped_step(profile, "Tree Search (LLM)", "follow-up: reused last node_ids")
            node_ids = memory.last_node_ids
            context  = memory.last_context
            # Record skipped disk steps for each node
            for nid in node_ids:
                _add_skipped_step(profile, f"PDF extract [{nid}]", "follow-up: reused last context")
        else:
            # ── Step 1: tree search
            console.print("[magenta][1/3] 🌐 Tree search (LLM)…[/magenta]")
            node_ids, thinking = tree_search(query, index, model, profile, memory)

            if not node_ids:
                console.print("[yellow]No relevant sections found. Try rephrasing.[/yellow]\n")
                render_profile(profile)
                continue

            if thinking:
                console.print(f"[dim]  reasoning: {thinking[:120]}{'…' if len(thinking)>120 else ''}[/dim]")
            console.print(f"[dim]  matched nodes: {', '.join(node_ids)}[/dim]")

            # ── Step 2: page retrieval
            console.print(f"\n[blue][2/3] 💾 Retrieving {len(node_ids)} section(s) from PDF…[/blue]")
            context = retrieve_pages(node_ids, structure, pdf_path, profile)

            if not context.strip():
                console.print("[yellow]Retrieved sections were empty. Try another query.[/yellow]\n")
                render_profile(profile)
                continue

        # ── Step 3: answer (streamed)
        console.print("\n[magenta][3/3] 🌐 Generating answer (LLM, streaming)…[/magenta]")
        answer = generate_answer(query, context, model, profile, memory)

        # Update memory
        memory.push(query, answer)
        memory.last_node_ids = node_ids
        memory.last_context  = context

        render_profile(profile)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HCV RAG Chat with pipeline profiling")
    parser.add_argument("--model",     default=DEFAULT_MODEL)
    parser.add_argument("--backend",   default=DEFAULT_BACKEND)
    parser.add_argument("--structure", default=DEFAULT_STRUCTURE)
    parser.add_argument("--pdf",       default=DEFAULT_PDF)
    args = parser.parse_args()

    chat(
        model=args.model,
        backend=args.backend,
        structure_path=args.structure,
        pdf_path=args.pdf,
    )
