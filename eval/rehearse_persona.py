"""Dress rehearsal of a live run without the robot: the course's simulated user plays a persona from its GOLD day
(eval/live/<name>/gold.json) and talks to our robot agent (RobotDayAgent) as the bridge would drive it: the 3 photos
first, then one answer per turn. The collected day is scored against the GOLD with the course scorer, and a report
shows per GOLD event whether it was found and typed right, per photo whether it got a time and people, the
duplicates, and the turn trace (what each answer added or filled).

    python eval/rehearse_persona.py damla --watch            # watch the conversation in the terminal
    python eval/rehearse_persona.py damla steven giray       # all three, reports only

The LLM is the local llama-server (DAY_AGENT_LLM_URL, default http://localhost:8080/v1), the same server the robot
agent uses. Photo seeds: with --vlm, Qwen-VL describes the real photo (needs the bridge's DASHSCOPE_API_KEY and
QWEN_BASE_URL); without it, a seed is built from the photo's note in the GOLD (what the photo shows, no time).
Output in output/rehearsal/<name>/: collected.json, conversation.csv, trace.json, scores.json, report.md.
"""

import argparse
import csv
import json
import os
import sys
from types import SimpleNamespace

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EVAL_DIR)
import course  # noqa: E402  (puts the course copies and our src on sys.path)

course.load()
from cltl.day_agent.agent import LLMExtractor  # noqa: E402
from cltl.day_agent.robot_agent import LIVE_MAX_ANSWERS, LIVE_MAX_EVENTS, RobotDayAgent  # noqa: E402

LIVE_DIR = os.path.join(EVAL_DIR, "live")
OUTPUT_DIR = os.path.join(course.REPO_ROOT, "output", "rehearsal")
DEFAULT_URL = "http://localhost:8080/v1"
SESSION = "rehearsal"
# The simulated user's turns stop when the agent asks the same thing this often in a row (as run_interview does)
MAX_REPEATS = 3
# A collected event that is not aligned but is this similar to an aligned GOLD event counts as a duplicate of it
DUPLICATE_SIMILARITY = 0.55  # the scorer's EVENT_THRESHOLD
SCORE_MODE = "jaccard"


def gold_photo_events(gold: dict) -> list:
    """(GOLD key, event) of the events with a photo, earliest first: the order the operator uploads them."""
    events = [(key, event) for key, event in gold.items() if key.startswith("event") and "photo" in event]
    return sorted(events, key=lambda item: item[1]["when"][0])


def seed_from_note(photo_id: str, event: dict) -> SimpleNamespace:
    """A stand-in for the VLM seed: the first clause of the photo's note as the label, the objects the photo shows
    (its gold 'what') as what, no time, and a person question when people are on it."""
    photo = event["photo"]
    label = photo.get("note", "an activity in your photo").split(",")[0].strip().rstrip(".")
    label = label[0].lower() + label[1:] if label else "an activity in your photo"
    what = list(photo.get("gold", {}).get("what", [])) if "what" in photo.get("fills", []) else []
    person = "with_whom" in photo.get("fills", [])
    return SimpleNamespace(photo_id=photo_id, event_label=label, what=what, where=[], when=[], people=[],
                           question="Who is the person in the photo?" if person else "",
                           target_person_id=f"{photo_id}:p1" if person else None)


def seed_from_vlm(photo_id: str, event: dict, folder: str):
    from part_b import vision  # the bridge's own VLM call (needs its Qwen settings)
    with open(os.path.join(folder, event["photo"]["file"]), "rb") as file:
        picture = file.read()
    return vision.analyze(photo_id, picture)


def describe_trace(entry: dict, agent) -> str:
    def label(event_id):
        event = agent.timeline.events.get(event_id)
        return f'{event_id} "{event.event_label}"' if event else event_id

    parts = [f"[{entry['kind'] or '?'}" + (f" {', '.join(label(i) for i in entry['about'])}" if entry["about"] else "")
             + "]"]
    for event_id in entry["added"]:
        event = agent.timeline.events.get(event_id)
        when = event.when[0] if event and event.when else "no time"
        parts.append(f"+ {label(event_id)} ({event.event_type if event else '?'}, {when})")
    for event_id, roles in entry["filled"].items():
        parts.append(f"filled {', '.join(roles)} in {label(event_id)}")
    if not entry["added"] and not entry["filled"]:
        parts.append("nothing new")
    return " · ".join(parts)


def converse(name: str, client, model: str, use_vlm: bool, watch: bool):
    folder = os.path.join(LIVE_DIR, name)
    with open(os.path.join(folder, "gold.json")) as file:
        gold = json.load(file)
    user = course.simulated_user().SimulatedUser(client, model, gold)
    robot = RobotDayAgent(make_extractor=lambda: LLMExtractor(client, model), max_answers=LIVE_MAX_ANSWERS,
                          max_events=LIVE_MAX_EVENTS)
    conversation = []

    def say(speaker, text):
        conversation.append((speaker, text))
        if watch:
            print(f"{'ROBOT' if speaker == 'Agent' else user.name.upper()}: {text}", flush=True)

    question = ""
    for n, (_, event) in enumerate(gold_photo_events(gold), start=1):
        photo_id = f"photo{n}"
        seed = seed_from_vlm(photo_id, event, folder) if use_vlm else seed_from_note(photo_id, event)
        if watch:
            print(f"  (photo {n}: {event['photo']['file']} -> \"{seed.event_label}\", what={seed.what})", flush=True)
        reply = robot.on_photo(SESSION, seed)
        question = reply.text or question
    say("Agent", question)
    agent = robot.agents[SESSION]
    repeats = 1
    while not agent.done:
        answer = "stop" if repeats >= MAX_REPEATS else user.respond(question)
        say(user.name, answer)
        reply = robot.on_turn(SESSION, SimpleNamespace(text=answer, level="unknown"))
        if watch and agent.trace:
            print("    " + describe_trace(agent.trace[-1], agent), flush=True)
        repeats = repeats + 1 if reply.text == question else 1
        question = reply.text
        say("Agent", question)
        if reply.finished:
            break
    return gold, robot, conversation


def duplicates(scorer, gold: dict, day: dict, alignment: list) -> list:
    """Collected events that are not aligned but look like an aligned GOLD event: (system key, GOLD key)."""
    gold_events = {k: v for k, v in gold.items() if k.startswith("event")}
    system_events = {k: v for k, v in day.items() if k.startswith("event")}
    aligned_system = {pair["system"] for pair in alignment}
    result = []
    for key, event in system_events.items():
        if key in aligned_system:
            continue
        best = max(((scorer.get_event_similarity(gold_event, event, SCORE_MODE), gold_key)
                    for gold_key, gold_event in gold_events.items()), default=(0, None))
        if best[0] >= DUPLICATE_SIMILARITY and best[1] in {pair["gold"] for pair in alignment}:
            result.append((key, best[1]))
    return result


def report(name: str, gold: dict, robot, conversation: list, model: str) -> str:
    scorer = course.scorer()
    import blanc as blanc_module
    snapshot = robot.finalize(SESSION)
    agent = robot.agents[SESSION]
    day = snapshot.day
    results = scorer.evaluate_day(gold, day, SCORE_MODE)
    events = results["events"]
    alignment = results["event_alignment"]
    chains = blanc_module.blanc(gold, day, alignment, scorer.jaccard_match)

    out = os.path.join(OUTPUT_DIR, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "collected.json"), "w") as file:
        json.dump(day, file, indent=2, ensure_ascii=False)
    with open(os.path.join(out, "trace.json"), "w") as file:
        json.dump(agent.trace, file, indent=2, ensure_ascii=False)
    with open(os.path.join(out, "conversation.csv"), "w", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Turn", "Turn nr.", "Speaker", "Response"])
        for i, (speaker, text) in enumerate(conversation):
            writer.writerow([f"turn{i + 1}", i, "AGENT" if speaker == "Agent" else speaker, text])
    scores = {"model": model, "answers": agent.answers, "events": events.to_dict(),
              "roles": {role: table.to_dict() for role, table in results["roles"].items()},
              "role_fillers": {role: table.to_dict() for role, table in results["role_fillers"].items()},
              "blanc": chains.get("blanc")}
    with open(os.path.join(out, "scores.json"), "w") as file:
        json.dump(scores, file, indent=2)

    gold_events = {k: v for k, v in gold.items() if k.startswith("event")}
    system_events = {k: v for k, v in day.items() if k.startswith("event")}
    by_gold = {pair["gold"]: pair for pair in alignment}
    lines = [f"# Rehearsal: {name}", "",
             f"Model `{model}` · {agent.answers} answers · {len(system_events)} collected events · "
             f"{len(gold_events)} GOLD events", "",
             f"**Events** P {events.precision:.2f} · R {events.recall:.2f} · F1 {events.f1:.2f}  ",
             "**Role fillers F1 (jaccard)** " + " · ".join(
                 f"{role} {table.f1:.2f}" for role, table in results["role_fillers"].items()),
             f"  \n**BLANC (with_whom)** {chains['blanc']:.2f}" if chains.get("blanc") is not None else "", "",
             "## GOLD events", "", "| GOLD | Label | Type | Found as | Type right | Similarity |",
             "|---|---|---|---|---|---|"]
    for key, event in gold_events.items():
        pair = by_gold.get(key)
        if pair:
            system = system_events[pair["system"]]
            right = "yes" if system.get("event_type") == event.get("event_type") else f"no ({system.get('event_type')})"
            found = f"{pair['system']} \"{pair['system_label']}\" {system['when'][0] if system.get('when') else ''}"
            lines.append(f"| {key} {event['when'][0]} | {event['event_label']} | {event['event_type']} | {found} | "
                         f"{right} | {pair['similarity']:.2f} |")
        else:
            lines.append(f"| {key} {event['when'][0]} | {event['event_label']} | {event['event_type']} | **missed** | | |")
    lines += ["", "## Photos", "", "| Photo | Event | Time | with_whom | what |", "|---|---|---|---|---|"]
    for photo_id, key in snapshot.photo_events.items():
        event = day.get(key, {})
        lines.append(f"| {photo_id} | {key} \"{event.get('event_label', '')}\" | "
                     f"{(event.get('when') or ['**none**'])[0]} | {', '.join(event.get('with_whom', [])) or '**none**'} | "
                     f"{', '.join(event.get('what', []))} |")
    dups = duplicates(scorer, gold, day, alignment)
    lines += ["", "## Duplicates", ""]
    lines += [f"- {key} \"{system_events[key]['event_label']}\" looks like {gold_key} "
              f"\"{gold_events[gold_key]['event_label']}\", which is already matched" for key, gold_key in dups] or ["None."]
    unmatched = [k for k in system_events if k not in {p["system"] for p in alignment} and k not in dict(dups)]
    lines += ["", "## Collected events without a GOLD match", ""]
    lines += [f"- {key} \"{system_events[key]['event_label']}\" ({system_events[key].get('event_type')}, "
              f"{(system_events[key].get('when') or ['no time'])[0]})" for key in unmatched] or ["None."]
    lines += ["", "## Turn trace", ""]
    for entry in agent.trace:
        lines.append(f"- **{entry['turn_id']}** {entry['question']}  \n  _{entry['answer']}_  \n  "
                     + describe_trace(entry, agent))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "report.md"), "w") as file:
        file.write(text)
    return text


def main():
    parser = argparse.ArgumentParser(description="Simulated dress rehearsal of a live run on a persona day")
    parser.add_argument("names", nargs="+", help="persona folders in eval/live, e.g. damla")
    parser.add_argument("--url", default=os.environ.get(course.LLM_URL_ENV) or DEFAULT_URL)
    parser.add_argument("--watch", action="store_true", help="print the conversation and trace while it runs")
    parser.add_argument("--vlm", action="store_true", help="describe the real photos with Qwen-VL (bridge settings)")
    args = parser.parse_args()
    from openai import OpenAI
    client = OpenAI(base_url=args.url, api_key=os.environ.get(course.LLM_TOKEN_ENV) or "none")
    model = client.models.list().data[0].id
    for name in args.names:
        print(f"=== {name} ({model})", flush=True)
        gold, robot, conversation = converse(name, client, model, args.vlm, args.watch)
        text = report(name, gold, robot, conversation, model)
        print("\n".join(text.splitlines()[2:6]))
        print(f"report: {os.path.join(OUTPUT_DIR, name, 'report.md')}\n", flush=True)


if __name__ == "__main__":
    main()
