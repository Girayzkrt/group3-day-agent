"""The course's turn-by-turn analyses of a conversation (ma-communicative-robots, src/cltl/emissor_evaluation) on our
live runs: dialogue acts (MIDAS), emotions (GO emotions), likelihood (masked language model) and coherence with an
LLM as a judge. The course runs them as notebooks; this runs the same models, scores and CSV format on the exported
EMISSOR scenarios with one command.

    python eval/course_analyses.py --course ../ma-communicative-robots --all
    python eval/course_analyses.py --course ../ma-communicative-robots <scenario id> --analyses emotion llm_judge

--course is the folder of a checkout of the course repository (its taggers are imported from there, unchanged).
A run is taken from output/live/<scenario id>/ (after score_live.py) or else runs/<scenario id>/, and must have been
exported (emissor/<scenario id>/text.json). Only the turns from our agent's first line on are analysed: the platform's
greeting before it is not our conversation. Turn and Speaker come from EMISSOR (LEOLANI / SPEAKER), as in the course.

Output, as the course notebooks write it: emissor/<scenario id>/evaluation/<scenario id>_<analysis>_evaluation.csv
(';'), plus output/live/course_analyses.csv with the mean score per run and speaker.
Needs the transformers package (the models download from huggingface.co the first time) and, for llm_judge, a
llama.cpp server (default http://localhost:8080/v1).
"""

import argparse
import csv
import json
import os
import re
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(EVAL_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
from cltl.day_agent.agent import OPENING  # noqa: E402

ANALYSES = ["dialogue_act", "emotion", "likelihood", "llm_judge"]
LIVE_OUTPUT = os.path.join(REPO_ROOT, "output", "live")
RUNS = os.path.join(REPO_ROOT, "runs")
RUNS_CSV = os.path.join(EVAL_DIR, "live", "runs.csv")
AGENT_SPEAKER = "LEOLANI"
# The models of the course notebooks
MIDAS_MODEL = "CLTL/midas-da-xlmroberta"
EMOTION_MODEL = "bhadresh-savani/bert-base-go-emotion"
LIKELIHOOD_MODEL = "google-bert/bert-base-uncased"
DEFAULT_LLM_URL = "http://localhost:8080/v1"
# The likelihood notebook cuts context and turn to this many words, as longer input breaks the token limit
MAX_WORDS = 250
# The score column of each analysis, for the summary
SCORE_COLUMNS = {"dialogue_act": ["da_score"], "emotion": ["emotion_score", "sentiment_score"],
                 "likelihood": ["llh"], "llm_judge": ["llm_coherence"]}
# The file name the course notebooks use for each analysis
FILE_NAMES = {"dialogue_act": "dialogue_act", "emotion": "emotion", "likelihood": "likelihood",
              "llm_judge": "llm_judge_llama_cpp"}


# ---------------------------------------------------------------------------------------------------------------------
# Turns
# ---------------------------------------------------------------------------------------------------------------------

def speaker(signal: dict):
    for mention in signal.get("mentions", []):
        for annotation in mention.get("annotations", []):
            if annotation.get("type") == "ConversationalAgent":
                return annotation.get("value")
    return None


def text(signal: dict) -> str:
    return signal.get("text") or "".join(signal.get("seq", []))


def read_turns(emissor_folder: str, sid: str) -> list:
    """(id, speaker, text) of the text signals in time order, from our agent's first line on."""
    path = os.path.join(emissor_folder, sid, "text.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing: export the run first (python -m part_b export {sid})")
    with open(path) as file:
        signals = sorted(json.load(file), key=lambda s: (s.get("time") or {}).get("start", 0))
    start = next((i for i, s in enumerate(signals) if text(s).startswith(OPENING[:40])), 0)
    return [(s["id"], speaker(s), text(s)) for s in signals[start:] if text(s).strip()]


def find_emissor(sid: str) -> str:
    for root in (os.path.join(LIVE_OUTPUT, sid), os.path.join(RUNS, sid)):
        if os.path.exists(os.path.join(root, "emissor", sid, "text.json")):
            return os.path.join(root, "emissor")
    raise FileNotFoundError(f"No exported EMISSOR scenario for {sid} in output/live or runs")


# ---------------------------------------------------------------------------------------------------------------------
# The analyses, as in the course notebooks
# ---------------------------------------------------------------------------------------------------------------------

class Analyses:
    def __init__(self, course: str, llm_url: str):
        if course not in sys.path:
            sys.path.insert(0, course)  # the course modules import themselves as src.cltl...
        self.llm_url = llm_url
        self.models = {}

    def model(self, name):
        if name not in self.models:
            if name == "dialogue_act":
                from src.cltl.emissor_evaluation.dialogue_act.midas_classifier import MidasDialogTagger
                self.models[name] = MidasDialogTagger(model_path=MIDAS_MODEL)
            elif name == "emotion":
                from src.cltl.emissor_evaluation.emotion.go_emotion_extractor import GoEmotionDetector
                self.models[name] = GoEmotionDetector(model=EMOTION_MODEL)
            elif name == "likelihood":
                from transformers import pipeline
                self.models[name] = pipeline("fill-mask", model=LIKELIHOOD_MODEL)
            elif name == "llm_judge":
                from openai import OpenAI
                client = OpenAI(base_url=self.llm_url, api_key="sk-no-key-required")
                self.models[name] = (client, client.models.list().data[0].id)
        return self.models[name]

    def dialogue_act(self, turns):
        from src.cltl.emissor_evaluation.dialogue_act.midas_classifier import get_dialogue_act_score
        tagger = self.model("dialogue_act")
        tagger.reset()  # every conversation starts without a previous utterance
        rows = []
        for turn_id, who, utterance in turns:
            acts = tagger.extract_dialogue_act(utterance)
            act = acts[0].value if acts else None
            rows.append({"Turn": turn_id, "Speaker": who, "Response": utterance, "dialogue_act": act,
                         "da_confidence": acts[0].confidence if acts else None,
                         "da_score": get_dialogue_act_score(act)})
        return rows

    def emotion(self, turns):
        from src.cltl.emissor_evaluation.emotion.emotion_types import EmotionType, get_emotion_score
        detector = self.model("emotion")

        def top(emotions, kind):
            typed = [e for e in emotions if e.type == kind]
            if not typed:
                return None, 0.0
            best = max(typed, key=lambda e: e.confidence)
            return best.value, best.confidence

        rows = []
        for turn_id, who, utterance in turns:
            emotions = detector.extract_text_emotions(utterance)
            go, go_confidence = top(emotions, EmotionType.GO)
            ekman, ekman_confidence = top(emotions, EmotionType.EKMAN)
            sentiment, sentiment_confidence = top(emotions, EmotionType.SENTIMENT)
            sentiment_score = (sentiment_confidence if sentiment == "positive" else
                               -sentiment_confidence if sentiment == "negative" else 0.0)
            rows.append({"Turn": turn_id, "Speaker": who, "Response": utterance, "go_emotion": go,
                         "go_confidence": go_confidence, "emotion_score": get_emotion_score(go),
                         "ekman_emotion": ekman, "ekman_confidence": ekman_confidence, "sentiment": sentiment,
                         "sentiment_confidence": sentiment_confidence, "sentiment_score": sentiment_score})
        return rows

    def likelihood(self, turns):
        model = self.model("likelihood")
        mask = model.tokenizer.mask_token

        def sentence_likelihood(context, target):
            context = " ".join(re.split(" ", context)[:MAX_WORDS])
            tokens = re.split(" ", target)[:MAX_WORDS]
            scores, max_scores, expected = [], [], []
            for index, token in enumerate(tokens):
                sequence = " ".join([context] + tokens[:index] + [mask] + tokens[index + 1:]).strip()
                results = model(sequence)
                expected.append(results[0]["token_str"])
                max_scores.append(results[0]["score"])
                scores.append(next((r["score"] for r in results if r["token_str"].lower().strip() == token.lower()), 0))
            return sum(scores) / len(scores), " ".join(expected), sum(max_scores) / len(max_scores)

        rows, context = [], ""
        for turn_id, who, utterance in turns:
            llh, model_turn, max_llh = sentence_likelihood(context, utterance)
            rows.append({"Turn": turn_id, "Speaker": who, "Response": utterance, "llh": llh, "model_turn": model_turn,
                         "max_llh": max_llh})
            context = utterance
        return rows

    def llm_judge(self, turns):
        client, model = self.model("llm_judge")
        rows, previous = [], {"role": "user", "content": ""}
        for turn_id, who, utterance in turns:
            turn = {"role": "assistant" if who == AGENT_SPEAKER else "user", "content": utterance}
            result = judge([previous, turn], client, model)
            rows.append({"Turn": turn_id, "Speaker": who, "Response": utterance,
                         "llm_coherence": result["coherence_score"], "llm_explanation": result["explanation"]})
            previous = turn
        return rows


# The prompt of the course notebook (llm_as_a_judge_llama_cpp.ipynb, get_judge_prompt_interlocutor)
JUDGE_PROMPT = """
### Role Assignment
You are a Coherence Evaluation Judge.
You will receive a pair of utterances from a **user** and an **assistant** as
interlocutors or the other way around.
Your job is to evaluate how coherent an **interlocutor’s response** is with
respect to the previous input of the other **interlocutor**.
The **interlocutor’s response** can be a follow up question to a previous statement,
the **interlocutor’s response** can be a related statement
or the **interlocutor’s response** can be an answer to a question of the **user**.
Always consider the coherence of the last utterance given the first
utterance in a pair of utterances.

### Task Definition
You must:
1. Assign a **coherence score** from **0.0 to 1.0**
2. Provide a **short explanation** (maximum 2 sentences)

### Output Format (STRICT)
Return ONLY:

<JSON>
{
  "coherence_score": float between 0.0 and 1.0,
  "explanation": "brief rationale"
}
</JSON>
"""


def judge(messages, client, model) -> dict:
    """As the course notebook: the pair as text in one user message, the score and explanation read back."""
    pair = "\n".join(f"Utterance {i + 1} ({m['role']}): {m['content']}" for i, m in enumerate(messages))
    try:
        completion = client.chat.completions.create(
            model=model, temperature=0.0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": pair}])
        response = completion.choices[0].message.content
    except Exception as error:
        return {"coherence_score": None, "explanation": f"Error calling llama.cpp server: {error}"}
    score = re.search(r'"coherence_score":\s*([\d.]+)', response)
    explanation = re.search(r'"explanation":\s*"([^"]+)"', response)
    if score and explanation:
        return {"coherence_score": float(score.group(1)), "explanation": explanation.group(1)}
    return {"coherence_score": None, "explanation": "Could not extract score and explanation from response"}


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def save(rows: list, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def averages(sid: str, analysis: str, rows: list) -> list:
    result = []
    for who in sorted({row["Speaker"] or "?" for row in rows}):
        for column in SCORE_COLUMNS[analysis]:
            values = [row[column] for row in rows if (row["Speaker"] or "?") == who and row[column] is not None]
            if values:
                result.append({"scenario_id": sid, "analysis": analysis, "speaker": who, "score": column,
                               "mean": round(sum(values) / len(values), 3), "turns": len(values)})
    return result


def update_summary(rows: list):
    path = os.path.join(LIVE_OUTPUT, "course_analyses.csv")
    done = {(r["scenario_id"], r["analysis"]) for r in rows}
    old = []
    if os.path.exists(path):
        with open(path, newline="") as file:
            old = [r for r in csv.DictReader(file) if (r["scenario_id"], r["analysis"]) not in done]
    os.makedirs(LIVE_OUTPUT, exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["scenario_id", "analysis", "speaker", "score", "mean", "turns"])
        writer.writeheader()
        writer.writerows(old + rows)
    return path


def main():
    parser = argparse.ArgumentParser(description="The course's turn analyses on our exported live runs")
    parser.add_argument("scenarios", nargs="*")
    parser.add_argument("--all", action="store_true", help="every run in eval/live/runs.csv with a scenario id")
    parser.add_argument("--course", required=True, help="folder of a ma-communicative-robots checkout")
    parser.add_argument("--analyses", nargs="+", choices=ANALYSES, default=ANALYSES)
    parser.add_argument("--llm-url", default=DEFAULT_LLM_URL, help="llama.cpp server for llm_judge")
    args = parser.parse_args()
    course = os.path.abspath(args.course)
    if not os.path.isdir(os.path.join(course, "src", "cltl", "emissor_evaluation")):
        parser.error(f"{course} is not a ma-communicative-robots checkout (no src/cltl/emissor_evaluation)")
    scenarios = list(args.scenarios)
    if args.all and os.path.exists(RUNS_CSV):
        with open(RUNS_CSV, newline="") as file:
            scenarios += [r["scenario_id"].strip() for r in csv.DictReader(file)
                          if r.get("scenario_id", "").strip() and r["scenario_id"].strip() not in scenarios]
    if not scenarios:
        parser.error("give scenario ids or --all")
    analyses = Analyses(course, args.llm_url)
    summary = []
    for sid in scenarios:
        try:
            emissor = find_emissor(sid)
            turns = read_turns(emissor, sid)
        except FileNotFoundError as error:
            print(f"{sid}: {error}", file=sys.stderr)
            continue
        print(f"{sid}: {len(turns)} turns from our agent's first line on", flush=True)
        for analysis in args.analyses:
            rows = getattr(analyses, analysis)(turns)
            path = os.path.join(emissor, sid, "evaluation", f"{sid}_{FILE_NAMES[analysis]}_evaluation.csv")
            save(rows, path)
            summary += averages(sid, analysis, rows)
            print(f"  {analysis}: {path}", flush=True)
    if summary:
        print(f"summary: {update_summary(summary)}")


if __name__ == "__main__":
    main()
