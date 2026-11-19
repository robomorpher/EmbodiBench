#!/usr/bin/env python3
import argparse
import os
import shutil
from zipfile import ZipFile
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = re.compile(r"\$\{ASSETS_PATH\}|\$ASSETS_PATH\b")


def extract_embodiments(directory):
    archive_path = directory.parent / "embodiments.zip"
    with ZipFile(archive_path) as archive:
        members = [member for member in archive.infolist()
                   if member.filename.startswith("embodiments/") and not member.is_dir()]
        if not members:
            raise ValueError(f"No embodiment assets in {archive_path.name}")
        for member in members:
            relative = Path(member.filename).relative_to("embodiments")
            target = directory / relative
            if ".." in relative.parts or not target.parent.resolve().is_relative_to(directory.resolve()):
                raise ValueError(f"Invalid embodiment archive path: {member.filename}")
            if target.exists() or target.is_symlink():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, NamedTemporaryFile(dir=target.parent, delete=False) as output:
                temp = Path(output.name)
                try:
                    shutil.copyfileobj(source, output)
                    output.close()
                    temp.chmod(member.external_attr >> 16 & 0o777 or 0o644)
                    try:
                        os.link(temp, target)
                    except FileExistsError:
                        pass
                finally:
                    temp.unlink(missing_ok=True)


def configure(template):
    target = template.with_name(template.name.removesuffix("_tmp.yml") + ".yml")
    source = template.read_text(encoding="utf-8")
    rendered = PLACEHOLDER.sub(lambda _: str(ROOT), source)
    if target.is_symlink():
        print(f"Keeping linked configuration {target.relative_to(ROOT)}")
        return
    if target.exists():
        current = target.read_text(encoding="utf-8")
        if current == rendered:
            return
        # A previous installation has the same template with another root.
        parts = [re.escape(part) for part in PLACEHOLDER.split(source)]
        pattern = parts[0]
        if len(parts) > 1:
            pattern += r"(?P<root>[^\r\n]+)" + r"(?P=root)".join(parts[1:])
        if not re.fullmatch(pattern, current):
            print(f"Keeping customized configuration {target.relative_to(ROOT)}")
            return

    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                           delete=False) as output:
        temp = Path(output.name)
        try:
            output.write(rendered)
            output.close()
            temp.chmod(template.stat().st_mode & 0o777)
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
    print(f"Configured {target.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description="Configure the downloaded embodiment assets.")
    parser.add_argument("--extract", action="store_true", help="Extract missing files from embodiments.zip first.")
    args = parser.parse_args()
    directory = ROOT / "assets" / "embodiments"
    if args.extract:
        extract_embodiments(directory)
    templates = sorted(directory.rglob("*_tmp.yml"))
    if not templates:
        raise SystemExit(f"No embodiment configuration templates found under {directory}.")
    for template in templates:
        configure(template)


if __name__ == "__main__":
    main()
