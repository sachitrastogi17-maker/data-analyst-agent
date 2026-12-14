# Data Analyst Agent

A tool-using language model agent that answers business questions on Gapminder data by writing SQL, running it, reading the result or the error, and revising its query until it can answer.

## Problem

A single attempt at text-to-SQL fails whenever the model guesses a table or column wrong. An agent loop can recover from these errors, but only if the loop checks the agent's work. This project builds the loop and measures it against a single attempt on the same 50 questions.

## Approach

```
question -> Thought -> Action (tool) -> Observation -> ... -> Final SQL + Answer
```

- **Tools:** describe tables, sample the distinct values of a column, and run a read-only SELECT (up to 20 rows returned).
- **Verification:** the schema is in the system prompt; a final answer is accepted only after the agent has run that exact query and seen its result. A final query that was never run is executed, and any error is returned to the agent as an observation.
- **Robust parsing:** only the first block of each reply is read, so text the model invents after its action is ignored; a bare SQL reply is treated as a query to run.
- **Safety:** write queries are blocked at the database level, and an 8-step limit stops a stuck agent.
- **Evaluation:** graded with the SQL Copilot Evals harness (50 questions, 6 question types, execution-based pass or fail).

## Results

Model: Qwen2.5-Coder-1.5B-Instruct, T4 GPU.

| System | Correct (of 50) |
|---|---|
| Single attempt | 15 (30%) |
| Agent, version 1 | 3 (6%) |
| **Agent, version 2** | **30 (60%)** |

Version 2 doubles the single-attempt score. None of its 30 correct answers came from recovering after an SQL error: the gain comes from checking every final query by running it and rejecting empty results, so recovering from errors remains the next improvement to make.

**Error analysis of version 1:** on every question the model wrote a final query immediately, using tables that do not exist, and the loop accepted it without running it, so there was never an error to recover from (average 1.0 steps). Version 2 adds the verification step above. Replaying the 50 recorded version 1 replies through version 2, none is accepted without being run (version 1: 50), and 47 have their SQL error returned to the agent for correction.

## Run

```
pip install plotly pandas
python "data analyst agent - Sachit Rastogi.py" --self-test
python "data analyst agent - Sachit Rastogi.py" --ask "Which continent had the highest average life expectancy in 2007?"
```

The notebook `Data Analyst Agent - Sachit Rastogi.ipynb` runs the single attempt and agent benchmark in Google Colab on a T4 GPU.

## Tech stack

Python, SQLite, Hugging Face Transformers, Google Colab

## Data and references

- Gapminder Foundation (gapminder.org), CC BY 4.0, via the excerpt bundled with plotly
- Anthropic, "Building effective agents"
- Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (2022)
