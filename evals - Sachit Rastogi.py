"""
SQL Copilot Evals - Sachit Rastogi
Measures how often a language model turns a business question into a correct SQL
answer, using 50 questions on Gapminder data (life expectancy, population and GDP
per capita for 142 countries, 1952 to 2007). Each question has a verified gold
query; the model's query and the gold query run on the same SQLite database and
the answer passes only if the results match. Failures are grouped by type.

Data: Gapminder Foundation (gapminder.org), CC BY 4.0, via the excerpt bundled with plotly.

Usage
  python evals.py --self-test
  python evals.py --backend hf --models Qwen/Qwen2.5-Coder-1.5B-Instruct
  python evals.py --backend ollama --models qwen2.5-coder:1.5b
  python evals.py --export-prompts prompts.csv
  python evals.py --backend replay --replay answers.csv --models "Model name"
"""
import argparse, csv, itertools, json, math, os, re, sqlite3, sys, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- database
def build_db(path=":memory:"):
    """Load Gapminder into two tables: countries and country_stats."""
    import plotly.express as px
    df = px.data.gapminder()
    if not hasattr(df, "to_sql"):          # newer plotly may return a narwhals frame
        df = df.to_pandas()
    con = sqlite3.connect(path)
    countries = df[["country", "continent", "iso_alpha", "iso_num"]].drop_duplicates()
    stats = df[["country", "year", "lifeExp", "pop", "gdpPercap"]].rename(
        columns={"lifeExp": "life_exp", "pop": "population", "gdpPercap": "gdp_per_capita"})
    con.execute("CREATE TABLE countries (country TEXT PRIMARY KEY, continent TEXT, iso_alpha TEXT, iso_num INTEGER)")
    con.execute("CREATE TABLE country_stats (country TEXT REFERENCES countries(country), year INTEGER, "
                "life_exp REAL, population INTEGER, gdp_per_capita REAL)")
    countries.to_sql("countries", con, if_exists="append", index=False)
    stats.to_sql("country_stats", con, if_exists="append", index=False)
    con.commit()
    return con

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

def sample_rows(con):
    out = []
    for t in ("countries", "country_stats"):
        cur = con.execute(f"SELECT * FROM {t} LIMIT 3")
        cols = [d[0] for d in cur.description]
        out.append(f"-- {t}: " + ", ".join(cols))
        out += ["-- " + ", ".join(map(str, r)) for r in cur.fetchall()]
    return "\n".join(out)

# ---------------------------------------------------------------- prompts
SYSTEM = ("You are a careful data analyst. Answer the user's question by writing one SQLite query. "
          "Return only the SQL, with no explanation.")

def make_prompt(question, variant, con):
    if variant == "basic":
        return f"Database schema:\n{SCHEMA}\n\nQuestion: {question}\nSQL:"
    if variant == "rich":
        return (f"Database schema:\n{SCHEMA}\n\nSample rows:\n{sample_rows(con)}\n\n"
                "Rules:\n- Use only these two tables and columns.\n"
                "- To filter by continent, join country_stats to countries on country.\n"
                "- Return the columns the question asks for (for 'which country', return the country name).\n"
                "- Do not round numbers.\n\n"
                f"Question: {question}\nSQL:")
    raise ValueError(variant)

def extract_sql(text):
    """Pull the SQL out of a model reply (handles ```sql fences and chatter)."""
    if text is None:
        return ""
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.S | re.I)
    if m:
        text = m.group(1)
    m = re.search(r"\b(WITH|SELECT)\b.*", text, re.S | re.I)
    if not m:
        return ""
    sql = m.group(0)
    return sql.split(";")[0].strip()

# ---------------------------------------------------------------- grading
def _norm(v):
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        return v.strip()
    return v

def _same(a, b):
    a, b = _norm(a), _norm(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-4, abs_tol=0.01)
    return a == b

def _rows_match(gold, pred):
    """Multiset match of rows, ignoring row order, with numeric tolerance."""
    if len(gold) != len(pred):
        return False
    left = list(pred)
    for g in gold:
        for i, p in enumerate(left):
            if all(_same(x, y) for x, y in zip(g, p)):
                del left[i]
                break
        else:
            return False
    return True

def results_match(gold, pred):
    """Pass if some choice of the model's columns reproduces the gold result.
    Extra columns are allowed (e.g. country AND its value), missing ones are not."""
    if not gold:
        return not pred
    k = len(gold[0])
    if not pred or len(pred[0]) < k or len(pred[0]) > 8:
        return False
    for cols in itertools.permutations(range(len(pred[0])), k):
        if _rows_match(gold, [tuple(r[c] for c in cols) for r in pred]):
            return True
    return False

def run_sql(con, sql, limit=5000):
    cur = con.execute(sql)
    return cur.fetchmany(limit)

def grade(con, gold_sql, pred_sql):
    """Return (passed, failure_type, detail)."""
    gold = run_sql(con, gold_sql)
    if not pred_sql:
        return False, "no sql", "reply had no SELECT query"
    try:
        pred = run_sql(con, pred_sql)
    except sqlite3.Error as e:
        msg = str(e)
        kind = "unknown column or table" if re.search(r"no such (column|table)", msg) else "sql error"
        return False, kind, msg
    if results_match(gold, pred):
        return True, "pass", ""
    if not pred:
        return False, "empty result", "query ran but returned nothing"
    if len(pred) != len(gold):
        return False, "wrong row count", f"{len(pred)} rows, expected {len(gold)}"
    if len(pred[0]) < len(gold[0]):
        return False, "missing column", f"{len(pred[0])} columns, expected {len(gold[0])}"
    return False, "wrong values", "right shape, wrong answer"

# ---------------------------------------------------------------- model backends
class HFModel:
    """Open model from Hugging Face, run on a local GPU."""
    def __init__(self, name):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype="auto", device_map="auto")
        self.torch = torch
    def __call__(self, system, prompt):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok([text], return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=256, do_sample=False)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

class OllamaModel:
    """Model served locally by Ollama (ollama.com)."""
    def __init__(self, name, url="http://localhost:11434/api/chat"):
        self.name, self.url = name, url
    def __call__(self, system, prompt):
        import urllib.request
        body = json.dumps({"model": self.name, "stream": False, "options": {"temperature": 0},
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["message"]["content"]

class ReplayModel:
    """Answers collected separately, e.g. from a chat interface, and replayed for grading."""
    def __init__(self, path, variant):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.answers = {(r["id"], r.get("prompt", variant)): r["response"] for r in rows}
        self.variant = variant
    def __call__(self, system, prompt, qid=None):
        return self.answers.get((str(qid), self.variant), "")

class OracleModel:
    """Returns the gold SQL. Used only to test the grader (should score 50/50)."""
    def __call__(self, system, prompt, gold=None):
        return f"```sql\n{gold};\n```"

# ---------------------------------------------------------------- runner
def load_evalset(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def evaluate(con, evalset, model, model_name, variant):
    rows = []
    for q in evalset:
        prompt = make_prompt(q["question"], variant, con)
        t0 = time.time()
        if isinstance(model, OracleModel):
            reply = model(SYSTEM, prompt, gold=q["gold sql"])
        elif isinstance(model, ReplayModel):
            reply = model(SYSTEM, prompt, qid=q["id"])
        else:
            reply = model(SYSTEM, prompt)
        secs = time.time() - t0
        sql = extract_sql(reply)
        passed, kind, detail = grade(con, q["gold sql"], sql)
        rows.append({"model": model_name, "prompt": variant, "id": q["id"],
                     "category": q["category"], "difficulty": q["difficulty"],
                     "question": q["question"], "gold sql": q["gold sql"], "model sql": sql,
                     "passed": int(passed), "failure type": kind, "detail": detail,
                     "seconds": round(secs, 2), "notes": ""})
        print(f"  [{model_name} | {variant}] Q{q['id']:>2} {'PASS' if passed else 'FAIL ' + kind}")
    return rows

def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

def summarise(rows, out):
    """Score table, charts and a short markdown report."""
    import pandas as pd
    df = pd.DataFrame(rows)
    df["config"] = df["model"].str.split("/").str[-1] + ", " + df["prompt"] + " prompt"
    overall = df.groupby("config")["passed"].agg(["sum", "count"]).rename(
        columns={"sum": "passed", "count": "questions"})
    overall["accuracy %"] = (100 * overall.passed / overall.questions).round(1)
    by_cat = df.pivot_table(index="category", columns="config", values="passed", aggfunc="mean").mul(100).round(0)
    fails = df[df.passed == 0].groupby(["config", "failure type"]).size().unstack(fill_value=0)
    overall.to_csv(out / "scores - Sachit Rastogi.csv")
    by_cat.to_csv(out / "accuracy by category - Sachit Rastogi.csv")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    by_cat.plot.bar(ax=axes[0], rot=0, width=0.8)
    axes[0].set_title("Accuracy by question type (%)"); axes[0].set_ylim(0, 105); axes[0].set_xlabel("")
    axes[0].legend(fontsize=8)
    if len(fails):
        fails.T.plot.barh(ax=axes[1], width=0.8)
        axes[1].set_title("Why answers failed (count)"); axes[1].set_ylabel(""); axes[1].legend(fontsize=8)
        from matplotlib.ticker import MaxNLocator
        axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        axes[1].axis("off")
    fig.suptitle("SQL Copilot Evals on Gapminder data - Sachit Rastogi")
    fig.tight_layout()
    fig.savefig(out / "eval charts - Sachit Rastogi.png", dpi=150)

    def md(t):
        try:
            return t.to_markdown()
        except ImportError:                     # tabulate not installed
            return "```\n" + t.to_string() + "\n```"
    best = overall.sort_values("accuracy %", ascending=False).iloc[0]
    lines = ["# SQL Copilot Evals - results", "",
             f"Best setup: **{overall.sort_values('accuracy %', ascending=False).index[0]}**, "
             f"{int(best.passed)}/{int(best.questions)} questions correct ({best['accuracy %']}%).", "",
             "## Score by setup", "", md(overall), "",
             "## Accuracy by question type (%)", "", md(by_cat), "",
             "## Failure types", "", md(fails) if len(fails) else "No failures.", "",
             "Every question and the model's SQL are in `all results - Sachit Rastogi.csv`. "
             "Every question, the model's SQL and its grade are in all results - Sachit Rastogi.csv, with a notes column for error analysis."]
    (out / "report - Sachit Rastogi.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + overall.to_string())
    return overall

# ---------------------------------------------------------------- self-test
def self_test(evalset_path):
    con = build_db()
    ev = load_evalset(evalset_path)
    assert len(ev) == 50
    for q in ev:                                   # every gold query runs and returns rows
        assert run_sql(con, q["gold sql"]), f"gold query {q['id']} is empty"
    rows = evaluate(con, ev, OracleModel(), "oracle", "basic")
    assert sum(r["passed"] for r in rows) == 50, "oracle should pass every question"
    g = lambda i: next(q for q in ev if q["id"] == str(i))["gold sql"]
    # the grader must reject wrong answers and accept harmless differences
    assert grade(con, g(19), "SELECT country, life_exp FROM country_stats WHERE year=2007 ORDER BY life_exp DESC LIMIT 1")[0]
    assert grade(con, g(11), "SELECT ROUND(AVG(life_exp), 2) FROM country_stats WHERE year=2007")[0]
    assert not grade(con, g(19), "SELECT country FROM country_stats WHERE year=1952 ORDER BY life_exp DESC LIMIT 1")[0]
    assert grade(con, g(19), "SELECT life_exp FROM country_stats WHERE year=2007 ORDER BY life_exp DESC LIMIT 1")[1] == "wrong values"
    assert grade(con, g(23), "SELECT country FROM country_stats WHERE continent='Africa' AND year=2007")[1] == "unknown column or table"
    assert grade(con, g(21), "SELECT country FROM country_stats WHERE year=2007 ORDER BY gdp_per_capita DESC LIMIT 3")[1] == "wrong row count"
    assert grade(con, g(8), "SELECT country FROM country_stats WHERE year=2007 AND life_exp<30")[1] == "empty result"
    assert grade(con, g(1), "")[1] == "no sql"
    assert extract_sql("Sure!\n```sql\nSELECT 1;\n```\nHope that helps") == "SELECT 1"
    print("\nSelf-test passed: 50/50 gold queries run, oracle scores 50/50, grader catches 6 kinds of wrong answer.")

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evalset", default=str(HERE / "eval set - Sachit Rastogi.csv"))
    ap.add_argument("--backend", choices=["hf", "ollama", "replay", "oracle"], default="hf")
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-Coder-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"])
    ap.add_argument("--prompts", nargs="+", default=["basic", "rich"], choices=["basic", "rich"])
    ap.add_argument("--replay", help="CSV with columns id, response (and optionally prompt_variant)")
    ap.add_argument("--out", default="results - Sachit Rastogi")
    ap.add_argument("--limit", type=int, help="only the first N questions (quick try)")
    ap.add_argument("--export-prompts", metavar="CSV", help="write the prompts to a CSV and stop")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        return self_test(a.evalset)
    con = build_db()
    ev = load_evalset(a.evalset)[: a.limit]
    if a.export_prompts:
        write_csv(a.export_prompts, [{"id": q["id"], "prompt": v,
                                      "prompt": SYSTEM + "\n\n" + make_prompt(q["question"], v, con),
                                      "response": ""} for v in a.prompts for q in ev])
        print(f"Wrote {len(ev) * len(a.prompts)} prompts to {a.export_prompts}. Paste each into a chatbot "
              "and put its reply in the response column, then run with --backend replay.")
        return
    out = Path(a.out); out.mkdir(exist_ok=True)
    rows = []
    for name in a.models:
        print(f"\nLoading {name} ...")
        if a.backend == "hf":
            model = HFModel(name)
        elif a.backend == "ollama":
            model = OllamaModel(name)
        elif a.backend == "oracle":
            model = OracleModel()
        for v in a.prompts:
            if a.backend == "replay":
                model = ReplayModel(a.replay, v)
            rows += evaluate(con, ev, model, name, v)
        if a.backend == "hf":
            del model
    write_csv(out / "all results - Sachit Rastogi.csv", rows)
    summarise(rows, out)
    print(f"\nSaved everything in '{out}/'.")

if __name__ == "__main__":
    main()
