from docutils import nodes
from sphinx.application import Sphinx
from sphinx.writers.html5 import HTML5Translator


class ResponsiveTableTranslator(HTML5Translator):
    """Render tables in a scrollable container."""

    def visit_table(self, node: nodes.Element) -> None:
        self.body.append('<div class="evalscope-table-scroll" tabindex="0">\n')
        super().visit_table(node)

    def depart_table(self, node: nodes.Element) -> None:
        super().depart_table(node)
        self.body.append('</div>\n')


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the HTML translator used by the documentation site."""
    app.set_translator('html', ResponsiveTableTranslator)
    return {'parallel_read_safe': True, 'parallel_write_safe': True}
