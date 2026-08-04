"""
Visualize EviSD case study JSONL as interactive HTML.

Groups samples by (uid, turn_step) so that correct and wrong rollouts of the
same question at the same step appear side by side, exposing the token-level
teacher-student contrast and its outcome-anchored credit correction.

Usage:
    python scripts/visualize_case_study.py case_study/step_330.jsonl
    python scripts/visualize_case_study.py case_study/step_330.jsonl -o viz.html --metric delta
    python scripts/visualize_case_study.py case_study/step_330.jsonl --paired-only
"""

import argparse
import json
import html
import os
from collections import defaultdict


METRICS = ["delta", "evisd_score", "evisd_bonus", "advantage_before", "advantage_after"]

CSS = """
body { font-family: 'Menlo', 'Consolas', monospace; font-size: 13px; background: #fafafa; margin: 20px; }
.group { border: 2px solid #1565c0; border-radius: 8px; margin-bottom: 28px; background: #fff; overflow: hidden; }
.group-header { background: #e3f2fd; padding: 8px 14px; font-size: 12px; color: #1565c0; font-weight: bold; }
.sample { border-top: 1px solid #e0e0e0; padding: 14px 16px; }
.sample.correct { border-left: 4px solid #4caf50; }
.sample.wrong { border-left: 4px solid #f44336; }
.meta { color: #555; font-size: 12px; margin-bottom: 8px; line-height: 1.6; }
.meta b { color: #222; }
.section-label { font-weight: bold; color: #333; margin: 10px 0 4px 0; font-size: 12px; }
.priv-prefix { background: #fff8e1; border-left: 3px solid #ffc107; padding: 6px 10px; margin: 6px 0;
               font-size: 11px; white-space: pre-wrap; max-height: 120px; overflow-y: auto; color: #6d4c00; }
.token-row { line-height: 2.2; word-wrap: break-word; }
.tok { display: inline-block; padding: 1px 2px; margin: 1px 0; border-radius: 3px; cursor: default;
       position: relative; border: 1px solid transparent; }
.tok.action-on { border-bottom: 2px solid #1565c0; }
.tooltip { display: none; position: absolute; bottom: 110%; left: 50%; transform: translateX(-50%);
           background: #222; color: #eee; padding: 6px 10px; border-radius: 4px; font-size: 11px;
           white-space: pre; z-index: 999; pointer-events: none; min-width: 220px; line-height: 1.5; }
.tok:hover .tooltip { display: block; }
.legend { margin: 10px 0; font-size: 12px; color: #555; }
.legend .swatch { display: inline-block; width: 14px; height: 14px; border-radius: 2px; vertical-align: middle; margin-right: 4px; }
.nav { position: sticky; top: 0; background: #fff; z-index: 100; padding: 10px 0; border-bottom: 1px solid #ddd; margin-bottom: 16px; }
.nav select, .nav input { font-size: 13px; padding: 4px 8px; }
.summary { background: #f5f5f5; border-radius: 6px; padding: 10px 14px; margin-bottom: 16px; font-size: 12px; color: #333; }
"""

JS = """
function filterSamples() {
  var at = document.getElementById('filter-action').value;
  var ds = document.getElementById('filter-ds').value;
  var rw = document.getElementById('filter-reward').value;
  var groups = document.querySelectorAll('.group');
  groups.forEach(function(g) {
    var samples = g.querySelectorAll('.sample');
    var anyVisible = false;
    samples.forEach(function(el) {
      var show = true;
      if (at !== 'all' && el.dataset.actionType !== at) show = false;
      if (ds !== 'all' && el.dataset.dataSource !== ds) show = false;
      if (rw === 'correct' && el.dataset.correct !== 'true') show = false;
      if (rw === 'wrong' && el.dataset.correct !== 'false') show = false;
      el.style.display = show ? '' : 'none';
      if (show) anyVisible = true;
    });
    g.style.display = anyVisible ? '' : 'none';
  });
}
"""


def diverging_color(v: float, absmax: float) -> str:
    if absmax < 1e-9:
        return "rgba(200,200,200,0.2)"
    t = min(abs(v) / absmax, 1.0)
    alpha = 0.05 + 0.55 * t
    if v >= 0:
        return f"rgba(0,128,0,{alpha:.2f})"
    else:
        return f"rgba(200,0,0,{alpha:.2f})"


def render_sample(record: dict, metric: str) -> str:
    pt = record["per_token"]
    tokens = pt["tokens"]
    values = pt[metric]
    action_mask = pt["action_mask"]

    absmax = max((abs(v) for v in values), default=1e-9)

    is_correct = record.get("is_correct", record.get("episode_reward", 0) > 0)
    css_class = "sample correct" if is_correct else "sample wrong"

    parts = []
    parts.append(f'<div class="{css_class}" '
                 f'data-action-type="{html.escape(record.get("action_type", ""))}" '
                 f'data-data-source="{html.escape(record.get("data_source", ""))}" '
                 f'data-correct="{"true" if is_correct else "false"}">')

    rew = record.get("episode_reward", 0)
    rew_icon = "&#9989;" if is_correct else "&#10060;"
    uid_str = str(record.get("uid", ""))[:12]
    traj_str = str(record.get("traj_uid", ""))[:12]
    parts.append(f'<div class="meta">')
    parts.append(f'{rew_icon} <b>reward={rew:.2f}</b> | '
                 f'action=<b>{html.escape(record.get("action_type", "?"))}</b> | '
                 f'ds=<b>{html.escape(record.get("data_source", "?"))}</b> | '
                 f'turn={record.get("turn_step", "")} | '
                 f'uid={uid_str} | traj={traj_str}'
                 f'</div>')

    priv = record.get("privileged_prefix", "")
    if priv:
        parts.append(f'<div class="section-label">Teacher Privileged Prefix:</div>')
        parts.append(f'<div class="priv-prefix">{html.escape(priv)}</div>')

    parts.append(f'<div class="section-label">Response Tokens (color = {html.escape(metric)}, '
                 f'<span style="border-bottom:2px solid #1565c0;padding-bottom:1px;">underline</span> = action mask):</div>')
    parts.append('<div class="token-row">')
    for j, tok_text in enumerate(tokens):
        v = values[j]
        bg = diverging_color(v, absmax)
        am = action_mask[j] if j < len(action_mask) else 0
        cls = "tok action-on" if am > 0.5 else "tok"

        tip_lines = [
            f"token: {repr(tok_text)}",
            f"student_lp: {pt['student_log_prob'][j]:.4f}",
            f"teacher_lp: {pt['teacher_log_prob'][j]:.4f}",
            f"delta: {pt['delta'][j]:.4f}",
            f"evisd_score: {pt['evisd_score'][j]:.4f}",
            f"evisd_bonus: {pt['evisd_bonus'][j]:.6f}",
            f"adv_before: {pt['advantage_before'][j]:.4f}",
            f"adv_after: {pt['advantage_after'][j]:.4f}",
            f"action_mask: {int(am > 0.5)}",
        ]
        tip = html.escape("\n".join(tip_lines))
        display = html.escape(tok_text) if tok_text.strip() else "&#x23B5;"
        parts.append(f'<span class="{cls}" style="background:{bg};">'
                     f'{display}<span class="tooltip">{tip}</span></span>')
    parts.append('</div>')
    parts.append('</div>')
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Visualize EviSD case study JSONL (grouped by question)")
    parser.add_argument("jsonl", help="Path to step_N.jsonl file")
    parser.add_argument("-o", "--output", default=None, help="Output HTML path (default: <input>.html)")
    parser.add_argument("--metric", default="delta", choices=METRICS, help="Metric to color-code tokens by")
    parser.add_argument("--paired-only", action="store_true",
                        help="Only show groups that have both correct and wrong rollouts")
    parser.add_argument("--top", type=int, default=None, help="Only render first N groups")
    args = parser.parse_args()

    if args.output is None:
        args.output = args.jsonl.replace(".jsonl", ".html")

    records = []
    with open(args.jsonl) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    # Group by (uid, turn_step)
    group_map = defaultdict(list)
    for r in records:
        key = (r.get("uid", r.get("traj_uid", "")), r.get("turn_step", 0))
        group_map[key].append(r)

    # Sort groups: paired (both correct & wrong) first, then by uid
    def group_sort_key(key):
        recs = group_map[key]
        has_correct = any(r.get("is_correct", r.get("episode_reward", 0) > 0) for r in recs)
        has_wrong = any(not r.get("is_correct", r.get("episode_reward", 0) > 0) for r in recs)
        is_paired = has_correct and has_wrong
        return (0 if is_paired else 1, key)

    sorted_keys = sorted(group_map.keys(), key=group_sort_key)

    if args.paired_only:
        sorted_keys = [k for k in sorted_keys
                       if any(r.get("is_correct", r.get("episode_reward", 0) > 0) for r in group_map[k])
                       and any(not r.get("is_correct", r.get("episode_reward", 0) > 0) for r in group_map[k])]

    if args.top:
        sorted_keys = sorted_keys[:args.top]

    action_types = sorted(set(r.get("action_type", "unknown") for r in records))
    data_sources = sorted(set(r.get("data_source", "unknown") for r in records))

    total_samples = sum(len(group_map[k]) for k in sorted_keys)
    paired_count = sum(1 for k in sorted_keys
                       if any(r.get("is_correct", r.get("episode_reward", 0) > 0) for r in group_map[k])
                       and any(not r.get("is_correct", r.get("episode_reward", 0) > 0) for r in group_map[k]))

    html_parts = []
    html_parts.append("<!DOCTYPE html><html><head><meta charset='utf-8'>")
    html_parts.append(f"<title>EviSD Case Study: {os.path.basename(args.jsonl)}</title>")
    html_parts.append(f"<style>{CSS}</style>")
    html_parts.append(f"<script>{JS}</script>")
    html_parts.append("</head><body>")

    # Nav bar
    html_parts.append('<div class="nav">')
    html_parts.append(f'<b>EviSD Case Study</b> &mdash; {os.path.basename(args.jsonl)} '
                     f'({len(sorted_keys)} groups / {total_samples} samples, colored by <b>{args.metric}</b>) &nbsp;')
    html_parts.append('Filter: ')
    html_parts.append('<select id="filter-action" onchange="filterSamples()">')
    html_parts.append('<option value="all">All actions</option>')
    for at in action_types:
        html_parts.append(f'<option value="{html.escape(at)}">{html.escape(at)}</option>')
    html_parts.append('</select> ')
    html_parts.append('<select id="filter-ds" onchange="filterSamples()">')
    html_parts.append('<option value="all">All datasets</option>')
    for ds in data_sources:
        html_parts.append(f'<option value="{html.escape(ds)}">{html.escape(ds)}</option>')
    html_parts.append('</select> ')
    html_parts.append('<select id="filter-reward" onchange="filterSamples()">')
    html_parts.append('<option value="all">All</option>')
    html_parts.append('<option value="correct">Correct only</option>')
    html_parts.append('<option value="wrong">Wrong only</option>')
    html_parts.append('</select>')
    html_parts.append('</div>')

    # Summary
    html_parts.append('<div class="summary">')
    html_parts.append(f'{len(sorted_keys)} groups | {paired_count} paired (correct+wrong) | '
                      f'{total_samples} total samples | '
                      f'<span style="border-left:4px solid #4caf50;padding-left:6px;">correct</span> '
                      f'<span style="border-left:4px solid #f44336;padding-left:6px;">wrong</span>')
    html_parts.append('</div>')

    # Legend
    html_parts.append('<div class="legend">')
    html_parts.append(f'<span class="swatch" style="background:rgba(0,128,0,0.4);"></span> positive {args.metric} (teacher prefers) &nbsp;&nbsp;')
    html_parts.append(f'<span class="swatch" style="background:rgba(200,0,0,0.4);"></span> negative {args.metric} (teacher rejects) &nbsp;&nbsp;')
    html_parts.append('<span style="border-bottom:2px solid #1565c0;padding-bottom:1px;">underline</span> = inside action tag')
    html_parts.append('</div>')

    # Render groups
    for gi, key in enumerate(sorted_keys):
        recs = group_map[key]
        uid, turn_step = key
        # Sort: correct first, then wrong
        recs_sorted = sorted(recs, key=lambda r: -r.get("episode_reward", 0))

        has_correct = any(r.get("is_correct", r.get("episode_reward", 0) > 0) for r in recs)
        has_wrong = any(not r.get("is_correct", r.get("episode_reward", 0) > 0) for r in recs)
        group_tag = "paired" if (has_correct and has_wrong) else ("correct-only" if has_correct else "wrong-only")

        html_parts.append(f'<div class="group">')
        html_parts.append(f'<div class="group-header">'
                          f'Group #{gi+1} | uid={str(uid)[:12]} | turn_step={turn_step} | '
                          f'{len(recs)} rollouts | {group_tag}'
                          f'</div>')
        for r in recs_sorted:
            html_parts.append(render_sample(r, args.metric))
        html_parts.append('</div>')

    html_parts.append("</body></html>")

    with open(args.output, "w") as f:
        f.write("\n".join(html_parts))

    print(f"Wrote {args.output} ({len(sorted_keys)} groups, {total_samples} samples, {paired_count} paired)")


if __name__ == "__main__":
    main()
