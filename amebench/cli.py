"""Command-line interface for checks, RISC-V benchmarks, and reports."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .perf import (
    PAIRS_TOTAL,
    PROCESS_REPEATS,
    PROTOCOL_VERSION,
    WARMUP_CALLS,
    PerfProtocolError,
    read_gate_verdict,
)
from .report import ReportError, build_leaderboard, load_results, write_reports
from .runners import RUNNERS, RunnerError, get_runner
from .tasks import load_task, task_names
from .verify import check_kernel, format_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="amebench", description="Honest operator-kernel benchmark checks")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("tasks", help="list bundled tasks")

    check = subparsers.add_parser("check", help="run anti-cheat checks on a Python kernel file")
    check.add_argument("kernel", help="Python file defining kernel(*inputs)")
    check.add_argument("--task", required=True, choices=task_names(), help="task name")
    check.add_argument("--agent", help="agent that produced the kernel, for leaderboard attribution")
    check.add_argument("--model", help="model that produced the kernel, for leaderboard attribution")
    check.add_argument("--json", action="store_true", help="emit the full JSON report")

    bench = subparsers.add_parser("bench", help="compile and measure a RISC-V C/assembly kernel")
    bench.add_argument("impl", help="C/assembly file exporting amebench_kernel")
    bench.add_argument("--task", required=True, choices=task_names(), help="task name")
    bench.add_argument("--runner", default="qemu", choices=sorted(RUNNERS), help="execution backend")
    bench.add_argument("--baseline", help="optional C/assembly file exporting amebench_baseline")
    bench.add_argument("--case", type=int, default=0, help="hidden test case index (default: 0)")
    bench.add_argument("--proxy", action="store_true", help="use the task's structured QEMU proxy case")
    bench.add_argument("--iterations", type=int, default=10, help="calls per measurement (default: 10)")
    bench.add_argument("--repeats", type=int, default=5, help="measurement repetitions (default: 5)")
    bench.add_argument("--timeout", type=float, default=120.0, help="compile/run timeout in seconds")
    bench.add_argument("--agent", help="agent that produced the kernel, for leaderboard attribution")
    bench.add_argument("--model", help="model that produced the kernel, for leaderboard attribution")
    bench.add_argument("--json", action="store_true", help="emit the full JSON benchmark result")

    perf = subparsers.add_parser(
        "perf",
        help=f"measure a correctness-gated RISC-V kernel with the {PROTOCOL_VERSION} protocol",
    )
    perf.add_argument("impl", help="C/assembly file exporting amebench_kernel")
    perf.add_argument("--task", required=True, choices=task_names(), help="task name")
    perf.add_argument("--baseline", required=True, help="scalar C baseline file exporting amebench_baseline")
    perf.add_argument("--runner", default="qemu", choices=sorted(RUNNERS), help="execution backend")
    perf.add_argument(
        "--protocol",
        default=PROTOCOL_VERSION,
        choices=[PROTOCOL_VERSION],
        help=f"performance protocol (default: {PROTOCOL_VERSION})",
    )
    perf.add_argument(
        "--correctness-verdict",
        choices=["pass", "fail", "error", "unknown"],
        default=None,
        help="correctness gate verdict; only 'pass' is measured (default: unknown, or derived from --gate-json)",
    )
    perf.add_argument(
        "--gate-json",
        help="prior check/bench/matrix JSON whose verdict gates this measurement",
    )
    perf.add_argument("--case", type=int, default=0, help="hidden test case index (default: 0)")
    perf.add_argument("--proxy", action="store_true", help="use the task's structured QEMU proxy case")
    perf.add_argument(
        "--process-repeats",
        type=int,
        default=PROCESS_REPEATS,
        help=f"process-level repeats (m3_perf_v1 minimum: {PROCESS_REPEATS})",
    )
    perf.add_argument("--inner-calls", type=int, default=1, help="kernel calls per timing sample (default: 1)")
    perf.add_argument(
        "--warmup",
        type=int,
        default=WARMUP_CALLS,
        help=f"warmup calls per implementation (m3_perf_v1 fixed: {WARMUP_CALLS})",
    )
    perf.add_argument(
        "--pairs",
        type=int,
        default=PAIRS_TOTAL,
        help=f"interleaved candidate/baseline pairs (m3_perf_v1 fixed: {PAIRS_TOTAL})",
    )
    perf.add_argument("--timeout", type=float, default=120.0, help="per compile/process-repeat timeout in seconds")
    perf.add_argument("--agent", help="agent that produced the kernel, for attribution")
    perf.add_argument("--model", help="model that produced the kernel, for attribution")
    perf.add_argument("--json", action="store_true", help="emit the full JSON performance result")

    report = subparsers.add_parser("report", help="build a leaderboard from check/bench JSON results")
    report.add_argument("results", nargs="*", help="result JSON files/directories (default: results/)")
    report.add_argument("--md", action="store_true", help="write leaderboard/README.md")
    report.add_argument("--json", action="store_true", help="write leaderboard/results.json")
    report.add_argument("--output", default="leaderboard", help="output directory (default: leaderboard/)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "tasks":
        for name in task_names():
            task = load_task(name)
            print(f"{name}\t{task['op']}\t{task['description']}")
        return 0

    if args.command == "check":
        result = check_kernel(args.kernel, args.task)
        if args.agent or args.model:
            result["source"] = {key: value for key, value in (("agent", args.agent), ("model", args.model)) if value}
        if args.json:
            print(format_json(result))
        else:
            print(f"{result['task']}: {result['verdict']}")
            for name, status in result["checks"].items():
                print(f"  {name}: {status}")
        return 0 if result["verdict"] == "pass" else 1

    if args.command == "bench":
        try:
            result = get_runner(args.runner).bench(
                args.impl,
                args.task,
                baseline=args.baseline,
                case=args.case,
                proxy=args.proxy,
                iterations=args.iterations,
                repeats=args.repeats,
                timeout=args.timeout,
            )
        except RunnerError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        if args.agent or args.model:
            result["source"] = {key: value for key, value in (("agent", args.agent), ("model", args.model)) if value}
        if args.json:
            print(format_json(result))
        else:
            print(f"{result['task']}: {result['cycles']} cycles, {result['instret']} instret on {result['runner']}")
            print(f"speedup_vs_baseline: {result['speedup_vs_baseline']}")
            print(result["notes"])
        return 0

    if args.command == "perf":
        verdict = args.correctness_verdict
        gate_source = "caller_argument" if verdict is not None else "none"
        gate_detail = None
        if args.gate_json:
            try:
                json_verdict, json_detail = read_gate_verdict(args.gate_json, args.task)
            except PerfProtocolError as error:
                print(f"error: {error}", file=sys.stderr)
                return 2
            if verdict is not None and verdict != json_verdict:
                print(
                    f"error: --correctness-verdict {verdict!r} disagrees with --gate-json verdict {json_verdict!r}",
                    file=sys.stderr,
                )
                return 2
            verdict = json_verdict
            gate_source = f"gate_json:{args.gate_json}"
            gate_detail = json_detail
        if verdict is None:
            verdict = "unknown"
        try:
            result = get_runner(args.runner).perf(
                args.impl,
                args.task,
                baseline=args.baseline,
                correctness_verdict=verdict,
                gate_source=gate_source,
                correctness_detail=gate_detail,
                case=args.case,
                proxy=args.proxy,
                warmup=args.warmup,
                pairs=args.pairs,
                process_repeats=args.process_repeats,
                inner_calls=args.inner_calls,
                timeout=args.timeout,
            )
        except RunnerError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        if args.agent or args.model:
            result["source"] = {key: value for key, value in (("agent", args.agent), ("model", args.model)) if value}
        if args.json:
            print(format_json(result))
        else:
            print(f"{result['task']}: status={result['status']} protocol={result['protocol_version']}")
            correctness = result["correctness"]
            print(f"correctness: verdict={correctness['verdict']} validated={correctness['validated']}")
            speedup = result.get("speedup")
            if speedup:
                print(
                    f"speedup: median={speedup['median']} min={speedup['min']} max={speedup['max']} "
                    f"MAD/median={speedup['mad_over_median']} noise={speedup['noise_status']}"
                )
            else:
                print("speedup: null (not measured)")
            print(result["notes"])
        return 0

    try:
        records = load_results(args.results or None)
        rows = build_leaderboard(records)
        written = write_reports(
            rows,
            args.output,
            markdown=args.md or not args.json,
            json_output=args.json or not args.md,
        )
    except ReportError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for path in written.values():
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
