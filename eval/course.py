"""The course's evaluation code (cltl/ma-communicative-robots, branch 2026): its scorer, simulated user and the two
example agents. They are unchanged copies in eval/course_eval (see the README there). The course code imports itself
as `src.cltl...`, so eval/course_eval goes first on sys.path; our own package (src/cltl/day_agent) goes on it too.

The 5 GOLD example days are the copies in tests/fixtures/example_days.
"""

import importlib
import os
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EVAL_DIR)
COURSE_EVAL = os.path.join(EVAL_DIR, "course_eval")
GROUP3_SRC = os.path.join(REPO_ROOT, "src")
EXAMPLE_DAYS = os.path.join(REPO_ROOT, "tests", "fixtures", "example_days")

# The LLM server: --url on the command line, or this variable (the same one the robot agent reads)
LLM_URL_ENV = "DAY_AGENT_LLM_URL"
LLM_TOKEN_ENV = "DAY_AGENT_LLM_TOKEN"
# Same default as the agent (robot_agent.py) and Lecture 5: llama-server with Qwen2.5-7B-Instruct Q4_K_M on 8080
DEFAULT_LLM_URL = "http://localhost:8080/v1"


def load():
    """Puts the course copies and our src on sys.path (course copies first)."""
    for path in (GROUP3_SRC, COURSE_EVAL):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    loaded = sys.modules.get("src")
    if loaded is not None and not os.path.abspath(getattr(loaded, "__file__", "") or "").startswith(COURSE_EVAL):
        raise RuntimeError(f"Another 'src' package is already imported ({loaded}); run from the group3 repo.")


def scorer():
    load()
    return importlib.import_module("src.cltl.task_evaluation.day_evaluation")


def simulated_user():
    load()
    return importlib.import_module("src.cltl.simulated_user.simulated_user")


def day_interviewer():
    load()
    return importlib.import_module("src.cltl.demo_chatbot.day_interviewer")


def example_days() -> list:
    """Paths of the 5 GOLD days, in name order."""
    return sorted(os.path.join(EXAMPLE_DAYS, name) for name in os.listdir(EXAMPLE_DAYS)
                  if name.endswith(".json") and not name.endswith("_meta.json"))


def llm_url(url: str = None) -> str:
    return url or os.environ.get(LLM_URL_ENV) or DEFAULT_LLM_URL
