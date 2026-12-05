import argparse

from pydantic import ValidationError
from pydantic_core import PydanticUndefined

from .config import Settings, load_settings


def add_settings_args(parser: argparse.ArgumentParser):
    """Add one --flag per Settings field, so any setting can be changed from the command line."""
    group = parser.add_argument_group("settings (override .env / READER_* variables)")
    for name, info in Settings.model_fields.items():
        ann = info.annotation
        typ = ann if ann in (int, float) else str
        default = "" if info.default is PydanticUndefined else f" (default: {info.default})"
        group.add_argument(f"--{name.replace('_', '-')}", dest=name, type=typ, default=None,
                           metavar=typ.__name__.upper(), help=f"{info.description or ''}{default}")


def build_parser() -> argparse.ArgumentParser:
    """Two commands: register (build the index from photos) and recognize (search it, e.g. with sketches)."""
    common = argparse.ArgumentParser(add_help=False)
    add_settings_args(common)

    parser = argparse.ArgumentParser(
        prog="face_reader",
        description="register uses --embed-model, recognize uses --query-embed-model.\n\n"
                    "  python main.py register --folder photos\n"
                    "  python main.py register --name alice\n"
                    "  python main.py recognize --source sketch.png --top-k 3",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    reg = sub.add_parser("register", parents=[common], help="add faces to the index")
    reg.add_argument("--name", help="person name (required for camera/video; overrides file stems for --folder)")
    reg.add_argument("--folder", help="folder of photos, one face each; name = file stem unless --name")
    reg.add_argument("--source", default="0", help="camera index or video path (default: 0)")
    reg.add_argument("--overwrite", action="store_true", help="start a fresh index instead of appending")

    rec = sub.add_parser("recognize", parents=[common], help="recognize faces against the index")
    rec.add_argument("--source", default="0", help="camera index, video path/URL or image path (default: 0)")
    rec.add_argument("--show", action=argparse.BooleanOptionalAction, default=None,
                     help="show a window (default: on for streams, off for images)")
    return parser


def main(argv=None):
    """Parse the command line and run the chosen command."""
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings(vars(args))
    except ValidationError as e:
        raise SystemExit(f"invalid settings:\n{e}")

    # imported here so --help doesn't wait for openvino to load
    from .sources import parse_source, is_image
    source = parse_source(args.source)

    if args.command == "register":
        from .tasks import register
        register.run(settings, name=args.name, folder=args.folder,
                     source=source, overwrite=args.overwrite)
    elif args.command == "recognize":
        from .tasks import recognize
        show = (not is_image(source)) if args.show is None else args.show
        recognize.run(settings, source=source, show=show)


if __name__ == "__main__":
    main()
