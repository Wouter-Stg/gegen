"""Stage 8: AI match summary from the computed stats. The LLM only writes prose; every number comes from our pipeline."""
import json

import anthropic

PROMPT = """You are a football analyst writing for an amateur coach. Below are automatically computed match stats
(image-space estimates from a single panning camera; Team A and Team B are labelled by kit colour; player ids are
tracker ids, not shirt numbers). Write a short match summary (~200 words): who controlled the ball, how possession
swung over time, passing quality, notable players by id, and 2-3 concrete coaching ideas. Use only the numbers given;
say when something is uncertain.

STATS:
{stats}

PASS/TURNOVER EVENTS BY MINUTE:
{per_minute}
"""


def summarise(stats, ev):
    per_minute = ev.assign(minute=(ev.t // 60).astype(int)).groupby(["minute", "kind", "team"]).size().unstack(fill_value=0)
    client = anthropic.Anthropic()
    msg = client.beta.messages.create(
        model="claude-opus-5-5",
        max_tokens=4000,
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": PROMPT.format(stats=json.dumps(stats, indent=1),
                                                              per_minute=per_minute.to_string())}],
    )
    if msg.stop_reason == "refusal":
        return "(summary unavailable)"
    return "".join(b.text for b in msg.content if b.type == "text")
