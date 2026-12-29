"""Install, start and manage the PathoEcology workbench."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

from . import __version__
from .installation import Installation


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pathoecology")
    parser.add_argument("--version", action="version", version=f"PathoEcology {__version__}")
    parser.add_argument(
        "--home", type=Path, help="Application data and managed environments directory"
    )
    sub = parser.add_subparsers(dest="command")
    serve = sub.add_parser("serve", help="Prepare the application and start the local workbench")
    for p in [parser, serve]:
        defaults = {} if p is parser else {"default": argparse.SUPPRESS}
        p.add_argument("--gpu", **({"default": "0"} if p is parser else defaults))
        p.add_argument("--port", type=int, **({"default": 8808} if p is parser else defaults))
        p.add_argument("--host", **({"default": "127.0.0.1"} if p is parser else defaults))
    sub.add_parser("install", help="Prepare all runtimes and resources without starting the server")
    sub.add_parser("doctor", help="Show installation and model resource readiness")
    resources = sub.add_parser("resources", help="Install or inspect versioned model resources")
    rsub = resources.add_subparsers(dest="resource_command", required=True)
    install = rsub.add_parser("install")
    install.add_argument("source")
    rsub.add_parser("status")
    analyze = sub.add_parser("analyze", help="Analyze a WSI using the installed complete pipeline")
    analyze.add_argument("slide", type=Path)
    analyze.add_argument(
        "--cancer-type", choices=["Bowel", "Kidney", "Breast", "Lung"], required=True
    )
    analyze.add_argument("--output", type=Path, required=True)
    analyze.add_argument("--gpu", default=argparse.SUPPRESS)
    qa = sub.add_parser("qa", help="Ask through the same release session used by the workbench")
    qa.add_argument("--case-bundle", type=Path, required=True)
    qa.add_argument("--question", required=True)
    qa.add_argument("--output-json", type=Path)
    qa.add_argument("--no-llm-planner", action="store_true")
    args = parser.parse_args(argv)
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "AMD64"}:
        parser.error("This release currently supports Linux x86-64 with an NVIDIA GPU.")
    if args.host != "127.0.0.1":
        parser.error("This release serves the workstation only. Use 127.0.0.1.")
    app = Installation.at(args.home)
    try:
        if (
            args.command == "doctor"
            or args.command == "resources"
            and args.resource_command == "status"
        ):
            receipt = json.loads(app.resources.read_text()) if app.resources.is_file() else None
            print(
                json.dumps(
                    {
                        "version": __version__,
                        "home": str(app.home),
                        "application": str(app.root),
                        "resources_installed": bool(receipt),
                        "release_integrity": app.release_status(),
                        "upstream_models_provisioned": (
                            app.root / "upstream_model_receipt.json"
                        ).is_file(),
                        "runtimes": {
                            name: app.runtime_python(name).is_file()
                            and (
                                app.runtime_python(name).parent.parent
                                / "pathoecology_environment.json"
                            ).is_file()
                            for name in ["analysis", "tiling"]
                        },
                        "resource_archive_discovered": bool(app.discover_resource_archive()),
                    },
                    indent=2,
                )
            )
            return
        if args.command == "resources":
            app.prepare_code()
            app.install_resources(args.source)
            return
        if args.command == "install":
            config, cfg = app.ready(gpu=args.gpu, port=args.port, host=args.host)
        else:
            config, cfg = app.offline(gpu=args.gpu, port=args.port)
        if args.command == "install":
            print("PathoEcology is ready. Run pathoecology to open the workbench.")
            return
        if args.command == "qa":
            cmd = [
                str(app.runtime_python("analysis")),
                str(app.root / "runtime/vqa/cli.py"),
                "--case-bundle",
                str(args.case_bundle.resolve()),
                "--question",
                args.question,
            ]
            if args.output_json:
                cmd.extend(["--output-json", str(args.output_json.resolve())])
            if args.no_llm_planner:
                cmd.append("--no-llm-planner")
            code = (
                "import runpy,sys; from pathlib import Path; app=Path(sys.argv.pop(1)); "
                "cfg=Path(sys.argv.pop(1)); sys.argv=sys.argv[1:]; "
                "runpy.run_path(str(app/'run.py'))['configure'](cfg); "
                "runpy.run_path(sys.argv[0],run_name='__main__')"
            )
            cmd = [
                str(app.runtime_python("analysis")),
                "-c",
                code,
                str(app.root),
                str(config),
                *cmd[1:],
            ]
        elif args.command == "analyze":
            contexts = {"Bowel": 0, "Kidney": 1, "Breast": 2, "Lung": 3}
            cmd = [
                str(app.runtime_python("analysis")),
                str(app.root / "run_pipeline.py"),
                "--config",
                str(config),
                "--wsi-path",
                str(args.slide.resolve()),
                "--output-dir",
                str(args.output.resolve()),
                "--case-id",
                args.slide.stem,
                "--cancer-type",
                args.cancer_type,
                "--cancer-type-id",
                str(contexts[args.cancer_type]),
                "--device",
                "cuda:0",
            ]
        else:
            print(
                f"PathoEcology workbench: http://{cfg['server']['host']}:{cfg['server']['port']}/en",
                flush=True,
            )
            cmd = [
                str(app.runtime_python("analysis")),
                str(app.root / "run.py"),
                "--config",
                str(config),
            ]
        subprocess.run(cmd, env=app.environment(), check=True)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"PathoEcology: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
