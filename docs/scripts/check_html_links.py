"""Check that a documentation rebuild preserves published pages and links."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

HOST = 'evalscope.readthedocs.io'
SITE_PREFIXES = ('en/latest/', 'zh-cn/latest/')


class Page(HTMLParser):
    """Collect the anchors and local HTML links on a built page."""

    def __init__(self, path: str) -> None:
        super().__init__()
        self.url = f'https://{HOST}/{path}'
        self.anchors: set[str] = set()
        self.hrefs: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if anchor := attributes.get('id'):
            self.anchors.add(anchor)
        if tag == 'a':
            if name := attributes.get('name'):
                self.anchors.add(name)
            if href := attributes.get('href'):
                self.hrefs.add(href)

    def targets(self) -> set[tuple[str, str, str]]:
        """Resolve links to pages in either language's latest build."""
        targets = set()
        for href in self.hrefs:
            url = urlsplit(urljoin(self.url, href))
            path = unquote(url.path).lstrip('/')
            if url.netloc != HOST or not path.startswith(SITE_PREFIXES):
                continue
            if path.endswith('/'):
                path += 'index.html'
            if path.endswith('.html'):
                targets.add((path, url.query, unquote(url.fragment)))
        return targets


def read_site(root: Path) -> dict[str, Page]:
    pages = {}
    for prefix in SITE_PREFIXES:
        language_root = root / prefix
        if not (language_root / 'index.html').is_file():
            raise ValueError(f'Missing Sphinx build: {language_root}')
        for file in language_root.rglob('*.html'):
            if '_static' in file.relative_to(language_root).parts:
                continue
            path = file.relative_to(root).as_posix()
            page = Page(path)
            page.feed(file.read_text(encoding='utf-8'))
            page.close()
            pages[path] = page
    return pages


def main() -> int:
    """Compare both language builds and report any lost link destinations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    try:
        baseline = read_site(args.baseline)
        candidate = read_site(args.candidate)
    except ValueError as error:
        parser.error(str(error))

    failures = []
    for path, old_page in sorted(baseline.items()):
        if path not in candidate:
            failures.append(f'Missing page: /{path}')
            continue
        new_page = candidate[path]
        for anchor in sorted(old_page.anchors - new_page.anchors):
            failures.append(f'Missing anchor: /{path}#{anchor}')
        for target, query, fragment in sorted(old_page.targets() - new_page.targets()):
            suffix = (f'?{query}' if query else '') + (f'#{fragment}' if fragment else '')
            failures.append(f'Missing link from /{path} to /{target}{suffix}')

    if failures:
        print('\n'.join(failures[:50]))
        print(f'{len(failures)} missing pages, anchors or links')
        return 1
    print(f'Preserved pages, anchors and internal links across {len(baseline)} pages.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
