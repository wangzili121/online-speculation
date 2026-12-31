"""AgentX 0.13.0 replay hooks. Independent implementation of PR12's wire contract."""
import json
import os
from pathlib import Path
import sqlite3
import time
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request


def install(root):
    """Apply only to a private copy. Refuse version/anchor changes."""
    def patch(name, anchor, new):
        path = root / name
        text = path.read_text()
        if text.count(anchor) != 1:
            raise ValueError("AIPerf anchor changed: " + name)
        text = text.replace(anchor, new)
        compile(text, name, "exec")
        path.write_text(text)

    anchor = "        return payload\n"
    patch("endpoints/openai_chat.py", anchor,
          "        from pace_bridge import request\n        request(request_info, payload)\n" + anchor)
    anchor = "            request_info, first_token_callback=first_token_callback\n        )\n        await self._send_inference_result_message(record)\n"
    patch("workers/worker.py", anchor,
          anchor + "        from pace_bridge import returned\n        returned(request_info, record.error is None)\n")
    anchor = "            if await self._try_payload_bytes_fast_path("
    patch("workers/worker.py", anchor, "            if not os.environ.get('TP4_AGENTX_LEDGER') and await self._try_payload_bytes_fast_path(")
    patch("workers/worker.py", "        x_request_id = str(uuid.uuid4())\n        x_correlation_id = credit_context.credit.x_correlation_id",
          "        import os\n        x_request_id = str(uuid.uuid4())\n        x_correlation_id = credit_context.credit.x_correlation_id")
    anchor = "                self._child_to_join[child_corr] = entries\n"
    patch("timing/branch_orchestrator.py", anchor, anchor +
          "                from pace_bridge import spawned\n"
          "                spawned(credit, child_corr, entries)\n")
    anchor = "        self.credit_issuer.replay_gate.close_root(root_corr)\n"
    patch("timing/strategies/agentic_replay.py", anchor,
          "        from pace_bridge import drain\n        drain(root_corr)\n" + anchor)


def db():
    path = Path(os.environ["TP4_AGENTX_LEDGER"])
    conn = sqlite3.connect(str(path) + ".db", timeout=30)
    conn.execute("CREATE TABLE IF NOT EXISTS calls (root TEXT, session TEXT, turn INTEGER, call TEXT PRIMARY KEY, ok INTEGER)")
    conn.execute("CREATE TABLE IF NOT EXISTS edges (session TEXT, turn INTEGER, source TEXT, spawn INTEGER)")
    return conn


def log(event, **data):
    row = dict(event=event, time_ns=time.time_ns(), **data)
    with open(os.environ["TP4_AGENTX_LEDGER"], "a") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


def spawned(credit, child, entries):
    # Capture the actual spawn and join gates, avoiding a race with later parent turns.
    with db() as conn:
        conn.execute("INSERT INTO edges VALUES(?,?,?,?)", (child, -1, credit.x_correlation_id, credit.turn_index))
        for entry in entries:
            if entry.gated_turn_index is not None:
                conn.execute("INSERT INTO edges VALUES(?,?,?,?)",
                             (entry.parent_correlation_id, entry.gated_turn_index, child, None))


def request(info, payload):
    root, session = info.root_correlation_id, info.x_correlation_id
    if not root or not session:
        raise ValueError("missing AgentX root/session")
    call = f"{session}:{info.turn_index}"
    with db() as conn:
        edges = conn.execute("SELECT source,spawn FROM edges WHERE session=? AND turn IN (-1,?)",
                             (session, info.turn_index)).fetchall()
        prior = conn.execute("SELECT call FROM calls WHERE root=? AND session=? AND ok=1 AND turn<? "
                             "ORDER BY turn DESC LIMIT 1", (root, session, info.turn_index)).fetchone()
        parents = [prior[0]] if prior else []
        for source, limit in edges:
            if limit is not None and prior:
                continue
            row = conn.execute("SELECT call FROM calls WHERE root=? AND session=? AND ok=1 "
                               "AND (? IS NULL OR turn<=?) ORDER BY turn DESC LIMIT 1",
                               (root, source, limit, limit)).fetchone()
            if row:
                parents.append(row[0])
        conn.execute("INSERT INTO calls VALUES(?,?,?,?,NULL)", (root, session, info.turn_index, call))
    metadata = dict(job_id=root, this_func_call=call, parent_func_calls=sorted(set(parents)),
                    cache_salt=os.environ["TP4_AGENTX_RUN"] + ":" + root)
    payload.update(metadata)
    log("send", **metadata)


def returned(info, ok):
    call = f"{info.x_correlation_id}:{info.turn_index}"
    with db() as conn:
        updated = conn.execute("UPDATE calls SET ok=? WHERE call=? AND ok IS NULL", (int(ok), call))
        if updated.rowcount != 1:
            raise ValueError("untracked or duplicated AgentX response")
    log("return", job_id=info.root_correlation_id, this_func_call=call, ok=ok)


def release_program(root, control):
    data = dict(run_id=os.environ["TP4_AGENTX_RUN"], program_id=root)
    req = Request(control + "/program-terminal", json.dumps(data).encode(),
                  {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["BENCH_ENGINE_TOKEN"]})
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 12
    delay = 0.05
    while True:
        try:
            with opener.open(req, timeout=max(0.1, deadline - time.monotonic())) as response:
                result = json.load(response)
            break
        except HTTPError as exc:
            exc.close()
            remaining = deadline - time.monotonic()
            if exc.code != 409 or remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(0.5, delay * 2)
    if result.get("released") is not True:
        raise ValueError("terminal not acknowledged")
    log("terminal", job_id=root, released=True)


def drain(root):
    with db() as conn:
        total, pending = conn.execute("SELECT count(*),sum(ok IS NULL) FROM calls WHERE root=?",
                                      (root,)).fetchone()
    if not total or pending:
        log("drain_skipped", job_id=root, calls=total, pending=pending or 0)
        return
    log("drain", job_id=root, calls=total)
    control = os.environ.get("TP4_AGENTX_CONTROL")
    if control:
        release_program(root, control)
