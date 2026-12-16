"""E5. Апробація: 12 багатокрокових сценаріїв, перевірка чекпойнтів і транскрипти."""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from tqdm import tqdm

from experiments.common import init, load_best, md_table, results_dir, write_section
from src.agent import SupportAgent
from src.config import resolve
from src.db import BillingDB
from src.llm import LLMClient


def check_dialog(checkpoints: dict[str, Any], called: list[str], answers: str) -> dict[str, Any]:
    """Перевірка чекпойнтів: інструменти (precision/recall) та згадки в тексті."""
    expected = set(checkpoints.get("expected_tools", []))
    allowed = expected | set(checkpoints.get("optional_tools", []))
    forbidden = set(checkpoints.get("forbidden_tools", []))
    used = set(called)
    missing = [p for p in checkpoints.get("must_mention", []) if not re.search(p, answers, re.IGNORECASE)]
    violated = [p for p in checkpoints.get("must_not", []) if re.search(p, answers, re.IGNORECASE)]
    result = {
        "tool_precision": len(used & allowed) / len(used) if used else 1.0,
        "tool_recall": len(used & expected) / len(expected) if expected else 1.0,
        "missing_tools": sorted(expected - used), "forbidden_used": sorted(used & forbidden),
        "missing_mentions": missing, "violations": violated,
    }
    result["success"] = not (result["missing_tools"] or result["forbidden_used"] or missing or violated)
    return result


def transcript(dialog: dict[str, Any], turns: list[tuple[str, Any]], verdict: dict[str, Any]) -> str:
    lines = [f"# {dialog['id']}: {dialog['title']}", "",
             f"Результат: {'✅ успіх' if verdict['success'] else '❌ не пройдено'}"]
    for key in ("missing_tools", "forbidden_used", "missing_mentions", "violations"):
        if verdict[key]:
            lines.append(f"- {key}: {', '.join(verdict[key])}")
    for user, reply in turns:
        lines += ["", f"**Клієнт:** {user}", ""]
        for call in reply.tool_trace:
            output = call["result"]
            if "results" in output:
                output = [r["section_id"] for r in output["results"]]
            lines.append(f"> 🔧 `{call['name']}({json.dumps(call['args'], ensure_ascii=False)})` → "
                         f"`{json.dumps(output, ensure_ascii=False)}`")
        lines += ["", f"**Агент:** {reply.text}", "",
                  f"*{reply.timings['total'] / 1000:.1f} с, токени {reply.usage['input']}/{reply.usage['output']}*"]
    return "\n".join(lines) + "\n"


async def run_dialogs(cfg: dict[str, Any], agent: SupportAgent, dialogs: list[dict[str, Any]],
                      folder: Path) -> pd.DataFrame:
    rows = []
    for dialog in tqdm(dialogs, desc="E5"):
        turns = []
        for text in dialog["turns"]:
            turns.append((text, await agent.chat(dialog["id"], text)))
        called = [c["name"] for _, reply in turns for c in reply.tool_trace]
        verdict = check_dialog(dialog["checkpoints"], called, "\n".join(r.text for _, r in turns))
        (folder / f"{dialog['id']}.md").write_text(transcript(dialog, turns, verdict), encoding="utf-8")
        rows.append({
            "id": dialog["id"], "сценарій": dialog["title"], "успіх": int(verdict["success"]),
            "precision": verdict["tool_precision"], "recall": verdict["tool_recall"],
            "ходів": len(turns), "викликів": len(called),
            "латентність, с": sum(r.timings["llm"] for _, r in turns) / len(turns) / 1000,
            "токени вхід": sum(r.usage["input"] for _, r in turns),
            "токени вихід": sum(r.usage["output"] for _, r in turns),
            "зауваження": "; ".join(f"{k}: {', '.join(verdict[k])}" for k in
                                    ("missing_tools", "forbidden_used", "missing_mentions", "violations")
                                    if verdict[k]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    started = time.time()
    cfg = init()
    out = results_dir(cfg)
    folder = out / "dialogs"
    folder.mkdir(exist_ok=True)
    dialogs = yaml.safe_load(resolve(cfg["paths"]["dialogs"]).read_text(encoding="utf-8"))
    best = load_best(cfg)
    mode = cfg["experiments"]["e5"]["mode"] or cfg["agent"]["default_mode"]
    if best["weight_dense"] is not None:
        cfg["hybrid"]["weight_dense"] = best["weight_dense"]
        cfg["bm25"]["stem_prefix"] = best["stem_prefix"]
        cfg["embeddings"]["default"] = best["dense_model"]
    cfg["agent"]["persist_history"] = False

    with tempfile.TemporaryDirectory() as tmp:
        db_copy = Path(tmp) / "mock.sqlite"
        shutil.copy(resolve(cfg["paths"]["mock_db"]), db_copy)
        agent = SupportAgent(cfg, mode, llm=LLMClient(cfg, cache_enabled=True), db=BillingDB(db_copy))
        frame = asyncio.run(run_dialogs(cfg, agent, dialogs, folder))
    frame.to_csv(out / "e5_dialogs.csv", index=False, encoding="utf-8-sig")

    table = frame[["id", "успіх", "precision", "recall", "ходів", "латентність, с", "зауваження"]]
    text = f"""## E5. Апробація: багатокрокові діалоги

{len(frame)} сценаріїв, режим агента `{mode}`, модель `{cfg['llm']['chat_model']}`.
Task success = викликані всі очікувані інструменти, немає заборонених, виконані must_mention і must_not.

{md_table(table, 2)}

Успішних сценаріїв: {frame['успіх'].sum()} з {len(frame)} ({frame['успіх'].mean():.0%}).
Precision інструментів — {frame['precision'].mean():.2f}, recall — {frame['recall'].mean():.2f}.
У середньому {frame['ходів'].mean():.1f} ходів на сценарій, {frame['латентність, с'].mean():.1f} с LLM на хід.
Токени: вхід {frame['токени вхід'].sum()}, вихід {frame['токени вихід'].sum()}.
Транскрипти — `dialogs/*.md`."""
    write_section(cfg, "e5", text, started)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
