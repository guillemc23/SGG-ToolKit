"""The ``eosgg`` command-line interface."""

import typer

from eosgg import __version__
from eosgg.cli import data, detector, sgg

app = typer.Typer(no_args_is_help=True, rich_markup_mode=None, help="eosgg command-line tools.")
app.add_typer(data.app, name="data")
app.add_typer(detector.app, name="detector")
app.add_typer(sgg.app, name="sgg")


@app.command(help="Print the eosgg version.")
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
