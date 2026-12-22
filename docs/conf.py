"""Sphinx configuration of the smorph documentation (shared by GitHub Pages and Read the Docs)."""

from importlib.metadata import version as _version

# -- Project -------------------------------------------------------------------------------------------------------
project = "smorph"
author = "Open Brain Institute"
copyright = "2026, Open Brain Institute"
# The version is that of the installed package, which hatch-vcs takes from the git tag (v0.1.0 gives 0.1.0).
release = _version("smorph")
version = ".".join(release.split(".")[:2])

# -- General -------------------------------------------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
]
exclude_patterns = ["_build"]
templates_path = ["_templates"]
# Every reference must resolve: an unresolved one is a warning, which the strict build turns into an error.
nitpicky = True

# -- Autodoc and autosummary ---------------------------------------------------------------------------------------
autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "show-inheritance": True,
}
autodoc_typehints = "signature"
autodoc_typehints_format = "short"
# A default value is shown as written in the source (``Neuron``), not as its repr.
autodoc_preserve_defaults = True
# The docstrings use the Google sections (Raises:).
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = False

# The docstrings of the properties and of the attributes start with a sentence that has a colon ("The name of the
# type: ``mushroom``, ..."). Napoleon reads such a line as "type: description" and turns the sentence into a type,
# which breaks the references. Keep the whole docstring as the description. (Napoleon is pinned in pyproject.toml.)
from sphinx.ext.napoleon.docstring import GoogleDocstring  # noqa: E402


def _consume_inline_attribute(self):
    first = self._lines.next()
    lines = [first, *self._dedent(self._consume_to_end())]
    return "", self.__class__(lines, self._config).lines()


GoogleDocstring._consume_inline_attribute = _consume_inline_attribute

# The constructors of the components take the internal readers of the files (``smorph.load`` builds them): these
# classes are not part of the public API.
nitpick_ignore = [
    ("py:class", "smorph._group.Group"),
    ("py:class", "smorph._io.OpenedFile"),
]

# -- Cross-references to other projects ---------------------------------------------------------------------------
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "h5py": ("https://docs.h5py.org/en/stable/", None),
    "morphio": ("https://morphio.readthedocs.io/en/latest/", None),
}

# -- HTML ----------------------------------------------------------------------------------------------------------
# The theme of the Open Brain Institute (pydata-sphinx-theme with the OBI colors, logo and favicon), as the
# documentation of MorphIO.
html_theme = "obi_sphinx_theme"
html_title = "smorph"
html_theme_options = {
    "icon_links": [
        {"name": "GitHub", "url": "https://github.com/openbraininstitute/smorph", "icon": "fa-brands fa-github"},
        {"name": "Open Brain Institute", "url": "https://www.openbraininstitute.org/", "icon": "fa-solid fa-globe"},
    ],
}


def _document_constants(app, what, name, obj, options, lines):
    """Gives the constants that ``smorph`` re-exports the ``#:`` comment of the module that defines them.

    Autodoc reads the comments of the module it documents, ``smorph``, which only imports the constants. Without
    the comment, it would document an instance by the docstring of its class (``dict``, ``tuple`` or ``int``).
    """
    if what != "data" or not name.startswith("smorph."):
        return
    from sphinx.pycode import ModuleAnalyzer

    short = name.rpartition(".")[2]
    for module in ("_arbors", "_io", "_spines", "_types"):
        documented = ModuleAnalyzer.for_module(f"smorph.{module}").find_attr_docs()
        if ("", short) in documented:
            lines[:] = documented["", short]
            return


def _resolve_builtin_type(app, doctree):
    """Resolves ``type`` (the builtin, in ``type[Soma]``) exactly.

    Sphinx searches an annotation name loosely, by the end of the names it documents, and then takes the
    properties called ``type`` (``Spine.type``, ``Section.type``) for the builtin.
    """
    from sphinx.addnodes import pending_xref

    for node in doctree.findall(pending_xref):
        if node.get("refdomain") == "py" and node.get("reftarget") == "type":
            node.attributes.pop("refspecific", None)


def setup(app):
    app.connect("doctree-read", _resolve_builtin_type)
    app.connect("autodoc-process-docstring", _document_constants, priority=100)
