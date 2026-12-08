import argparse
import json
import logging
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Group 3 photo and speech module")
    sub = parser.add_subparsers(dest="command", required=True)
    robot = sub.add_parser("robot", help="Connect to the Leolani tenant")
    robot.add_argument("--agent", default="part_b.example_agent:PhotoAgent", help="module:factory")
    robot.add_argument("--mode", choices=["rehearsal", "simulated", "live"], default="rehearsal")
    robot.add_argument("--windows-voice", action="store_true", help="Speak replies through this Windows PC")
    export = sub.add_parser("export", help="Package a recorded scenario for Part C")
    export.add_argument("scenario_id")
    sources = export.add_mutually_exclusive_group()
    sources.add_argument("--recorder", type=Path, help="Local EMISSOR storage root")
    sources.add_argument("--url", help="EMISSOR base URL, e.g. http://localhost:8002/emissor")
    for p in (robot, export):
        p.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    if args.command == "robot":
        from .robot import run
        try:
            run(args)
        except KeyboardInterrupt:
            pass
    else:
        from .export import export_run
        print(json.dumps(export_run(args.runs, args.scenario_id, args.recorder, args.url), indent=2))


if __name__ == "__main__":
    main()
