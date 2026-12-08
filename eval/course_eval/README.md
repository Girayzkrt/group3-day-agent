# Copy of the course scorer (do not edit)

These files are unchanged copies from https://github.com/cltl/ma-communicative-robots, branch `2026`,
commit `053442c` (scorer last changed in `dddc13a`, 2026-12-07):

| Here | Course repo |
|---|---|
| `src/cltl/task_evaluation/day_evaluation.py` | same path |
| `src/cltl/demo_chatbot/day_statistics.py` | same path (imported by the scorer) |
| `src/__init__.py`, `src/cltl/*/__init__.py` | same paths |

The folder layout is kept so the scorer's own import (`from src.cltl.demo_chatbot.day_statistics import ...`)
works without changes. `eval/course.py` puts this folder first on `sys.path`, so
`from src.cltl.task_evaluation.day_evaluation import evaluate_files` loads this copy.

To update: copy the two files again from the course repo, run `diff` to check, and update the commit above.
Our own code never changes these files: fixes go to the course, not here.
