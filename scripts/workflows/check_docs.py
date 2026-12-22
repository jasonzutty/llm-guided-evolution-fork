"""Check inline local links and images in repository Markdown without network access."""

import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
TARGET = re.compile(
    r"""\]\(\s*(?:<([^>]+)>|([^\s)]+))|(?:href|src)=["']([^"']+)["']""",
    re.IGNORECASE,
)


def check_file(source: Path) -> list[str]:
    errors = []
    fence = None
    for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        marker = line.lstrip()[:3]
        if marker in ("```", "~~~") and fence in (None, marker):
            fence = None if fence else marker
            continue
        if fence:
            continue
        for match in TARGET.finditer(line):
            target = next(part for part in match.groups() if part)
            url = urlsplit(target)
            if url.scheme or url.netloc or not url.path:
                continue
            path = unquote(url.path)
            base = ROOT if path.startswith("/") else source.parent
            destination = (base / path.lstrip("/")).resolve()
            if not destination.is_relative_to(ROOT) or not destination.exists():
                errors.append(f"{source.relative_to(ROOT)}:{number}: missing {target}")
    return errors


def main() -> None:
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "*.md"],
        cwd=ROOT,
        text=True,
    ).split("\0")
    sources = [ROOT / path for path in paths if path and (ROOT / path).is_file()]
    errors = [error for source in sources for error in check_file(source)]
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked local links in {len(sources)} Markdown files.")


if __name__ == "__main__":
    main()
