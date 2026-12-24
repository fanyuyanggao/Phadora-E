"""Command line: python main.py {gui, download, predict, train, evaluate, check}."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parser():
    parser = argparse.ArgumentParser(prog="phadora_e", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("gui", help="open the graphical interface")
    p.add_argument("--model", help="model folder to open")
    p.add_argument("--data", help="training table to fill in")

    p = commands.add_parser("download", help="download the published model from Hugging Face")
    p.add_argument("--out", help="model folder (default: models/Phadora-E)")

    p = commands.add_parser("train", help="train a model")
    p.add_argument("--data", required=True, help="training table (.csv, .xlsx or .json)")
    p.add_argument("--out", required=True, help="output folder; an interrupted run continues")
    p.add_argument("--preset", choices=("full", "quick", "test"), default="full")
    p.add_argument("--config", help="JSON file with settings that differ from the defaults")
    p.add_argument("--name", help="name stored in the model")
    p.add_argument("--phases", nargs="+", choices=("BCC", "FCC"))
    p.add_argument("--max-elements", type=int, choices=(2, 3, 4))
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--jobs", type=int, default=-1, help="CPU cores for the forests (-1: all)")
    p.add_argument("--json-progress", action="store_true", help=argparse.SUPPRESS)

    p = commands.add_parser("predict", help="predict one alloy or a table")
    p.add_argument("--model", help="model folder (default: models/Phadora-E)")
    p.add_argument("--composition", help="for example CoCrFeMnNi or 'Nb:0.4 Ti:0.4 Zr:0.2'")
    p.add_argument("--phase", choices=("BCC", "FCC"))
    p.add_argument("--input", help="table with the columns phase and composition")
    p.add_argument("--output", help=".csv or .xlsx")
    p.add_argument("--method", choices=("CPA", "PAW", "OTHER"), default="CPA")
    p.add_argument("--max-level", type=int, choices=(2, 3, 4), help="use only the levels up to this one")
    p.add_argument("--no-floor", action="store_true", help="do not raise C' and C44 to 1 GPa")
    p.add_argument("--training-data", help="training table of the model (optional)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--json-progress", action="store_true", help=argparse.SUPPRESS)

    p = commands.add_parser("evaluate", help="compare predictions with a table of reference C11, C12, C44")
    p.add_argument("--model", help="model folder (default: models/Phadora-E)")
    p.add_argument("--input", required=True)
    p.add_argument("--output", help="folder for predictions.csv and accuracy.csv")
    p.add_argument("--max-level", type=int, choices=(2, 3, 4))
    p.add_argument("--training-data")
    p.add_argument("--device", default="cpu")

    p = commands.add_parser("check", help="check a training table")
    p.add_argument("--data", required=True)
    return parser


def _reporter(as_json):
    """Progress as readable lines, or as JSON lines for the graphical interface."""
    last = [None]

    def report(fraction, message=""):
        if as_json:
            print(json.dumps(dict(progress=round(fraction, 4), message=message)), flush=True)
            return
        head = message.split(", epoch")[0]
        if head != last[0]:
            last[0] = head
            print(f"{100 * fraction:5.1f}%  {head}", flush=True)
    return report


def train(args):
    from .training import Trainer, TrainingConfig
    config = TrainingConfig.load(args.config) if args.config else TrainingConfig.preset(args.preset)
    if args.name:
        config.name = args.name
    if args.phases:
        config.phases = tuple(args.phases)
    if args.max_elements:
        config.max_level = args.max_elements
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stop = out / "STOP"
    stop.unlink(missing_ok=True)
    report = _reporter(args.json_progress)
    with (out / "train.log").open("a", encoding="utf-8") as log:
        seen = [None]

        def both(fraction, message):
            head = message.split(", epoch")[0]
            if head != seen[0]:
                seen[0] = head
                log.write(f"{100 * fraction:5.1f}%  {head}\n")
                log.flush()
            report(fraction, message)
        model = Trainer(args.data, out, config, args.device, args.jobs, both, stop.exists).run()
    print(json.dumps(dict(done=str(model))) if args.json_progress else f"Model saved in {model}", flush=True)


def _records(args):
    from .chemistry import make_record
    from .dataset import load_records
    if args.input:
        return load_records(args.input, default_phase=args.phase, default_method=args.method)
    if not (args.composition and args.phase):
        raise ValueError("Give --composition and --phase, or --input")
    return [make_record(args.phase, args.composition, args.method, record_id=args.composition)]


def download(args):
    from .hub import SERVER, REPOSITORY, download_model
    print(f"Downloading {SERVER}/{REPOSITORY}", flush=True)
    folder = download_model(args.out, progress=lambda f, name: print(f"{100 * f:5.1f}%  {name}", flush=True))
    print(f"Model saved in {folder}")


def _load(args):
    """The predictor for --model, or for the downloaded model."""
    from .hub import default_folder
    from .model import Predictor
    folder = args.model or default_folder()
    if not args.model and not (folder / "config.json").is_file():
        raise ValueError(f"No model in {folder}. Download it with the command 'download', or give --model")
    return Predictor(folder, args.device, args.training_data)


def predict(args):
    from .dataset import write_table
    from .model import result_rows
    records = _records(args)
    report = _reporter(args.json_progress)
    model = _load(args)
    results = model.predict(records, cap=args.max_level, floor=not args.no_floor,
                            progress=(lambda f: report(f, "predicting")) if args.json_progress else None)
    if args.output:
        write_table(args.output, result_rows(results))
        print(f"{len(results)} predictions written to {args.output}")
    else:
        for r in results:
            c0 = f"{r['C0']:.4f} ({r['C0_low']:.4f} to {r['C0_high']:.4f})" if r["C0"] is not None else "not defined"
            print(f"{r['id']} [{r['phase']}]  C11 {r['C11']:.1f}  C12 {r['C12']:.1f}  C44 {r['C44']:.1f} GPa  C0 {c0}"
                  + (f"  ({r['notes']})" if r["notes"] else ""))


def evaluate(args):
    import numpy as np

    from .dataset import load_records, write_csv
    from .elastic import contrast_factors
    from .model import result_rows
    from .training import accuracy
    records = load_records(args.input, labels=True)
    results = _load(args).predict(records, cap=args.max_level)
    table = []
    for phase in ("BCC", "FCC"):
        # Repeated records of one composition count once.
        groups = {}
        for i, r in enumerate(records):
            if r.phase == phase:
                groups.setdefault(r.group, []).append(i)
        if groups:
            y = np.array([np.mean([records[i].y for i in g], 0) for g in groups.values()])
            p = np.array([np.mean([[results[i][c] for c in ("C11", "C12", "C44")] for i in g], 0) for g in groups.values()])
            table.append(dict(phase=phase, compositions=len(groups), **accuracy(y, p, contrast_factors(y, phase), contrast_factors(p, phase))))
    for row in table:
        print("  ".join(f"{k}={v}" for k, v in row.items()))
    if args.output:
        rows = [dict(row, **{f"{c}_reference": v for c, v in zip(("C11", "C12", "C44"), r.y)})
                for row, r in zip(result_rows(results), records)]
        write_csv(Path(args.output) / "predictions.csv", rows)
        write_csv(Path(args.output) / "accuracy.csv", table)


def check(args):
    from .dataset import summary_text, training_set
    print(summary_text(training_set(args.data)[1]))


def gui(args):
    from .gui import run
    run(args.model, args.data)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = _parser().parse_args(argv)
    try:
        {"download": download, "train": train, "predict": predict, "evaluate": evaluate, "check": check, "gui": gui}[args.command](args)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        if getattr(args, "json_progress", False):
            print(json.dumps(dict(error=str(error))), flush=True)
        else:
            print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
