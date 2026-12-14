"""
Data Analyst Agent - Sachit Rastogi
A tool-using agent that answers business questions on Gapminder data by writing
SQL, running it, reading the result or the error, and revising until it can answer.

Loop: question -> Thought -> Action (tool) -> Observation -> ... -> Final SQL + Answer.
Tools: describe-tables, sample-values, run-sql (read-only SELECT, up to 20 rows).
Safeguards: the schema is in the system prompt; a Final SQL is accepted only after
the agent has run that query and seen its result (an unrun Final SQL is executed and
any error is returned as an Observation); only the first block of each reply is
read; writes are blocked; an 8-step limit applies.

Data: Gapminder Foundation (gapminder.org), CC BY 4.0, via the excerpt bundled with plotly.

Usage
  python agent.py --self-test
  python agent.py --ask "Which continent had the highest average life expectancy in 2007?"
  python agent.py --eval --evalset evalset.csv --evals-py evals.py
"""
import argparse, csv, importlib.util, json, re, sqlite3, sys, time
from pathlib import Path

MAX_STEPS = 8

# ---------------------------------------------------------------- database
def build_db():
    import plotly.express as px
    df = px.data.gapminder()
    if not hasattr(df, "to_sql"):
        df = df.to_pandas()
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE countries (country TEXT PRIMARY KEY, continent TEXT, iso_alpha TEXT, iso_num INTEGER)")
    con.execute("CREATE TABLE country_stats (country TEXT, year INTEGER, life_exp REAL, population INTEGER, gdp_per_capita REAL)")
    df[["country", "continent", "iso_alpha", "iso_num"]].drop_duplicates().to_sql("countries", con, if_exists="append", index=False)
    df[["country", "year", "lifeExp", "pop", "gdpPercap"]].rename(
        columns={"lifeExp": "life_exp", "pop": "population", "gdpPercap": "gdp_per_capita"}
    ).to_sql("country_stats", con, if_exists="append", index=False)
    return con

# ---------------------------------------------------------------- tools
class Tools:
    def __init__(self, con):
        self.con = con
        con.execute("PRAGMA query_only = ON")    # the agent can read but never change the data

    def describe_tables(self, _=""):
        out = []
        for (t,) in self.con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
            cols = self.con.execute(f"PRAGMA table_info({t})").fetchall()
            out.append(f"{t}(" + ", ".join(f"{c[1]} {c[2]}" for c in cols) + ")")
        return "\n".join(out) + "\nNotes: years are 1952, 1957, ..., 2007. Join country_stats to countries on country."

    def run_sql(self, query):
        q = query.strip().rstrip(";")
        if not re.match(r"(?is)^\s*(select|with)\b", q):
            return "ERROR: only read-only SELECT queries are allowed."
        try:
            cur = self.con.execute(q)
            rows = cur.fetchmany(21)
        except sqlite3.Error as e:
            return f"ERROR: {e}"
        cols = [d[0] for d in cur.description]
        if not rows:
            return "The query ran but returned 0 rows."
        lines = [" | ".join(cols)] + [" | ".join(_fmt(v) for v in r) for r in rows[:20]]
        if len(rows) > 20:
            lines.append("... (more rows not shown)")
        return "\n".join(lines)

    def sample_values(self, arg):
        m = re.match(r"\s*(\w+)\.(\w+)\s*$", arg)
        if not m:
            return "ERROR: use the form table.column, e.g. countries.continent"
        t, c = m.groups()
        try:
            vals = self.con.execute(f"SELECT DISTINCT {c} FROM {t} LIMIT 25").fetchall()
        except sqlite3.Error as e:
            return f"ERROR: {e}"
        return ", ".join(_fmt(v[0]) for v in vals)

    def call(self, name, arg):
        fn = {"describe-tables": self.describe_tables, "run-sql": self.run_sql,
              "sample-values": self.sample_values}.get(name)
        return fn(arg) if fn else f"ERROR: unknown tool '{name}'. Use describe-tables, run-sql or sample-values."

def _fmt(v):
    return f"{v:,.2f}" if isinstance(v, float) else str(v)

# ---------------------------------------------------------------- prompt
SCHEMA = """CREATE TABLE countries (
  country TEXT PRIMARY KEY,   -- e.g. 'India', 'United States', 'Korea, Rep.'
  continent TEXT,             -- 'Africa', 'Americas', 'Asia', 'Europe', 'Oceania'
  iso_alpha TEXT,             -- ISO 3166 alpha-3 code, e.g. 'IND'
  iso_num INTEGER
);
CREATE TABLE country_stats (
  country TEXT,               -- joins to countries.country
  year INTEGER,               -- every 5 years: 1952, 1957, ..., 2007
  life_exp REAL,              -- life expectancy at birth, in years
  population INTEGER,
  gdp_per_capita REAL         -- US dollars, inflation-adjusted
);"""

SYSTEM = f"""You are a data analyst agent. You answer questions about this SQLite database by running SQL.

Database schema (these are the ONLY tables and columns):
{SCHEMA}

Tools:
- run-sql: runs one SQLite SELECT query and shows the result or the error. Input: the SQL.
- sample-values: shows distinct values of a column. Input: table.column
- describe-tables: shows tables and columns. Input: nothing.

Each turn, write EXACTLY ONE block, then stop and wait for the Observation.

To use a tool:
Thought: <what you need to find out>
Action: run-sql
Input: <one SELECT query>

Only after you have SEEN the result of your query in an Observation:
Final SQL: <the SELECT query whose result answers the question>
Answer: <one short sentence using the numbers from the Observation>

Rules: run your query with run-sql first. Never write an Observation yourself. If a query fails or looks wrong, fix it and run it again.
Return the columns the question asks for (for 'which country', the country name)."""

_MARK = re.compile(r"^\s*(Final SQL|Action|Observation)\s*:", re.I | re.M)

def _clean_sql(text):
    text = re.sub(r"```(?:sql|sqlite)?", "", text, flags=re.I).replace("```", "")
    text = re.split(r"\n\s*(?:Answer|Thought|Action|Observation|Final SQL)\s*:", text, flags=re.I)[0]
    m = re.search(r"\b(WITH|SELECT)\b.*", text, re.S | re.I)
    return m.group(0).split(";")[0].strip() if m else text.strip().split(";")[0].strip()

def parse(reply):
    """Return ('final', sql, answer), ('tool', name, input) or ('bad', reply, '').
    Small models often write several blocks (and even invent Observations) in one reply:
    only the first Action or Final SQL counts, and nothing after an invented Observation."""
    text = reply.split("Observation:")[0] if not reply.lstrip().lower().startswith("observation") else ""
    m = _MARK.search(text)
    if m and m.group(1).lower() == "final sql":
        body = text[m.end():]
        ans = re.search(r"\n\s*Answer\s*:\s*(.*)", body, re.S | re.I)
        return "final", _clean_sql(body), (ans.group(1).strip().split("\n")[0] if ans else "")
    if m and m.group(1).lower() == "action":
        body = text[m.end():]
        name = re.match(r"\s*`?([A-Za-z_-]+)", body)
        name = name.group(1).lower().replace("_", "-") if name else ""
        inp = re.search(r"\n\s*Input\s*:\s*(.*)", body, re.S | re.I)
        inp = inp.group(1) if inp else body[len(name) + 1:]
        inp = re.split(r"\n\s*(?:Thought|Action|Final SQL|Answer)\s*:", inp, flags=re.I)[0].strip()
        if name == "run-sql":
            inp = _clean_sql(inp)
        return "tool", name, inp.strip("` \n")
    sql = _clean_sql(text)
    if re.match(r"(?is)^\s*(select|with)\b", sql):      # bare SQL: treat it as a run_sql action
        return "tool", "run-sql", sql
    return "bad", reply, ""

def _norm_sql(q):
    return re.sub(r"\s+", " ", (q or "").strip().rstrip(";")).lower()

# ---------------------------------------------------------------- the agent loop
def run_agent(question, model, tools, max_steps=MAX_STEPS, verbose=True):
    """The final answer is only accepted once the agent has run that exact query and seen
    its result. A Final SQL that was never run is executed by the harness: an error goes back
    to the agent as an Observation, a good result is shown so it can confirm or fix it."""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Question: {question}"}]
    trace, last_ok_sql, seen_ok = [], None, set()

    def observe(text):
        msgs.append({"role": "user", "content": f"Observation:\n{text}"})

    for step in range(1, max_steps + 1):
        reply = model(msgs)
        kind, a, b = parse(reply)
        msgs.append({"role": "assistant", "content": reply.split("Observation:")[0].strip() or reply.strip()})
        if kind == "final":
            if _norm_sql(a) in seen_ok:
                if verbose: print(f"  step {step}: FINAL  {a[:90]}")
                trace.append({"step": step, "type": "final", "sql": a, "answer": b})
                return {"question": question, "final sql": a, "answer": b, "steps": step,
                        "stopped": "final", "trace": trace}
            obs = tools.run_sql(a)                      # never accept an answer that was not run
            ok = not obs.startswith("ERROR") and not obs.startswith("The query ran but returned 0")
            if ok:
                seen_ok.add(_norm_sql(a)); last_ok_sql = a
                msg = (f"You gave a Final SQL before running it. Here is its result:\n{obs}\n"
                       "If this answers the question, reply with Final SQL and Answer again. Otherwise fix the query.")
            else:
                msg = f"Your Final SQL was not accepted because running it gave: {obs}\nFix the query and run it with run-sql."
            if verbose: print(f"  step {step}: final rejected (not run yet) -> {obs.splitlines()[0][:60]}")
            trace.append({"step": step, "type": "final-rejected", "sql": a, "observation": obs[:500]})
            observe(msg)
            continue
        if kind == "tool":
            obs = tools.call(a, b)
            if a == "run-sql" and not obs.startswith("ERROR"):
                last_ok_sql = b
                if not obs.startswith("The query ran but returned 0"):
                    seen_ok.add(_norm_sql(b))
            if verbose: print(f"  step {step}: {a}({b[:70]!r}) -> {obs.splitlines()[0][:60] if obs else ''}")
            trace.append({"step": step, "type": "tool", "tool": a, "input": b, "observation": obs[:500]})
            observe(obs)
        else:
            if verbose: print(f"  step {step}: (reply not in the format, asking again)")
            trace.append({"step": step, "type": "format-error", "reply": reply[:300]})
            msgs.append({"role": "user", "content": "Reply with ONE block: Thought/Action/Input to run a query, "
                                                    "or Final SQL/Answer after you have seen its result."})
    # stopping rule: out of steps, fall back to the last query that ran without an error
    return {"question": question, "final sql": last_ok_sql or "", "answer": "", "steps": max_steps,
            "stopped": "step-limit", "trace": trace}

# ---------------------------------------------------------------- models
class HFChat:
    def __init__(self, name):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.tok = torch, AutoTokenizer.from_pretrained(name)
        self.m = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", device_map="auto")
    def __call__(self, msgs):
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok([text], return_tensors="pt").to(self.m.device)
        with self.torch.no_grad():
            out = self.m.generate(**ids, max_new_tokens=300, do_sample=False)
        reply = self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return reply.split("Observation:")[0]          # the model must not invent tool results

class OllamaChat:
    def __init__(self, name):
        self.name = name
    def __call__(self, msgs):
        import urllib.request
        body = json.dumps({"model": self.name, "stream": False, "messages": msgs,
                           "options": {"temperature": 0, "stop": ["Observation:"]}}).encode()
        req = urllib.request.Request("http://localhost:11434/api/chat", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["message"]["content"]

class ScriptedModel:
    """Plays back fixed replies. Used only to test the loop without an AI."""
    def __init__(self, replies):
        self.replies = list(replies)
    def __call__(self, msgs):
        return self.replies.pop(0) if self.replies else "I am not sure."

# ---------------------------------------------------------------- evaluation
def load_grader(path):
    spec = importlib.util.spec_from_file_location("evalsharness", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def run_eval(model, model_name, con, evalset_path, evals_py, out):
    ev = load_grader(evals_py)
    with open(evalset_path, newline="", encoding="utf-8") as f:
        qs = list(csv.DictReader(f))
    tools, rows = Tools(con), []
    for q in qs:
        print(f"Q{q['id']}: {q['question']}")
        t0 = time.time()
        r = run_agent(q["question"], model, tools)
        passed, kind, detail = ev.grade(con, q["gold sql"], r["final sql"])
        n_errors = sum(1 for t in r["trace"] if t["type"] in ("tool", "final-rejected")
                       and t.get("observation", "").startswith("ERROR"))
        recovered = bool(passed and n_errors)
        rows.append({"model": model_name, "system": "agent", "id": q["id"], "category": q["category"],
                     "question": q["question"], "final sql": r["final sql"], "answer": r["answer"],
                     "passed": int(passed), "failure type": kind, "steps": r["steps"],
                     "stopped": r["stopped"], "sql errors seen": n_errors,
                     "recovered after error": int(recovered), "seconds": round(time.time() - t0, 1),
                     "trace": json.dumps(r["trace"])[:4000]})
        print(f"   -> {'PASS' if passed else 'FAIL ' + kind}  ({r['steps']} steps)")
    out.mkdir(exist_ok=True)
    with open(out / "agent results - Sachit Rastogi.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    n = len(rows); p = sum(r["passed"] for r in rows)
    summary = {"model": model_name, "passed": p, "questions": n, "accuracy %": round(100 * p / n, 1),
               "average steps": round(sum(r["steps"] for r in rows) / n, 2),
               "recovered after error": sum(r["recovered after error"] for r in rows),
               "hit step limit": sum(r["stopped"] == "step-limit" for r in rows),
               "finals rejected before running": sum(sum(t["type"] == "final-rejected" for t in json.loads(r["trace"]))
                                                     for r in rows if r["trace"].endswith("]"))}
    (out / "agent summary - Sachit Rastogi.json").write_text(json.dumps(summary, indent=2))
    print("\n" + json.dumps(summary, indent=2))
    return summary

# ---------------------------------------------------------------- self-test
def self_test():
    con = build_db(); tools = Tools(con)
    good = ("SELECT s.country FROM country_stats s JOIN countries c ON s.country=c.country "
            "WHERE c.continent='Africa' AND s.year=2007 ORDER BY s.gdp_per_capita DESC LIMIT 1")
    q = "Which African country had the highest GDP per capita in 2007?"

    # 1. error, then a fix with a join, then a final it has seen
    script = [
        "Thought: Get the top country.\nAction: run-sql\nInput: SELECT country FROM country_stats WHERE continent='Africa' AND year=2007 ORDER BY gdp_per_capita DESC LIMIT 1",
        "Thought: continent is in countries.\nAction: sample-values\nInput: countries.continent",
        f"Thought: Fix with a join.\nAction: run-sql\nInput: ```sql\n{good};\n```",
        f"Final SQL: {good}\nAnswer: Gabon.",
    ]
    r = run_agent(q, ScriptedModel(script), tools)
    assert r["stopped"] == "final" and r["steps"] == 4
    assert r["trace"][0]["observation"].startswith("ERROR: no such column")
    assert "Gabon" in r["trace"][2]["observation"] and "Africa" in r["trace"][1]["observation"]

    # 2. a Final SQL with invented tables straight away is NOT accepted
    script = ["Final SQL: SELECT gdp FROM africa_stats WHERE year = 2007\nAnswer: Probably Nigeria.",
              f"Thought: fix\nAction: run-sql\nInput: {good}",
              f"Final SQL: {good}\nAnswer: Gabon."]
    r = run_agent(q, ScriptedModel(script), tools, verbose=False)
    assert r["trace"][0]["type"] == "final-rejected" and "no such table" in r["trace"][0]["observation"]
    assert r["stopped"] == "final" and r["final sql"] == good

    # 3. a correct Final SQL that was never run is executed and shown first, then accepted
    r = run_agent(q, ScriptedModel([f"Final SQL: {good}\nAnswer: Gabon.", f"Final SQL: {good}\nAnswer: Gabon."]), tools, verbose=False)
    assert [t["type"] for t in r["trace"]] == ["final-rejected", "final"] and "Gabon" in r["trace"][0]["observation"]

    # 4. a reply with several blocks and an invented Observation: only the first block counts
    multi = (f"Thought: run it\nAction: run-sql\nInput: {good}\nObservation: country\nNigeria\n"
             "Final SQL: SELECT 'Nigeria'\nAnswer: Nigeria")
    assert parse(multi) == ("tool", "run-sql", good)
    # 5. bare SQL counts as a run_sql action
    assert parse("```sql\nSELECT COUNT(*) FROM countries;\n```")[:2] == ("tool", "run-sql")

    # 6. writes are blocked, and a stuck agent stops at the step limit
    assert tools.run_sql("DROP TABLE countries").startswith("ERROR: only read-only")
    r2 = run_agent("q", ScriptedModel(["blah"] * 10), tools, verbose=False)
    assert r2["stopped"] == "step-limit" and r2["final sql"] == ""
    print("\nSelf-test passed: errors reach the agent, a Final SQL is never accepted before it has been run "
          "and seen, invented tables are rejected, multi-block replies are cut to the first block, "
          "writes are blocked, and the step limit stops a stuck agent.")

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ask")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--evalset", default="eval set - Sachit Rastogi.csv")
    ap.add_argument("--evals-py", default="evals - Sachit Rastogi.py", help="path to the SQL Copilot Evals grader")
    ap.add_argument("--backend", choices=["hf", "ollama"], default="hf")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--out", default="agent results - Sachit Rastogi")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    con = build_db()
    model = HFChat(a.model) if a.backend == "hf" else OllamaChat(a.model)
    if a.ask:
        r = run_agent(a.ask, model, Tools(con))
        print("\nFinal SQL:", r["final sql"], "\nAnswer:", r["answer"] or "(no answer, stopped at step limit)")
    if a.eval:
        run_eval(model, a.model, con, a.evalset, a.evals_py, Path(a.out))

if __name__ == "__main__":
    main()
