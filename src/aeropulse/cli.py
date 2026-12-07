"""Command-line interface for AERO-PULSE."""

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from aeropulse.config import settings
from aeropulse.utils import set_seed, setup_logging

app = typer.Typer(
    name="aeropulse",
    help="AERO-PULSE: Regime-Aware Hybrid RUL Prognostics Engine",
    add_completion=False,
)
console = Console()

# Sub-commands
data_app = typer.Typer(help="Data management commands")
app.add_typer(data_app, name="data")


@app.callback()
def main(
    seed: int = typer.Option(42, help="Random seed"),
    log_level: str = typer.Option("INFO", help="Logging level"),
) -> None:
    """Initialize AERO-PULSE CLI."""
    set_seed(seed)
    setup_logging(log_level)


@data_app.command("download")
def data_download(
    output_dir: Path = typer.Option(
        settings.data_dir / "raw",
        help="Output directory for raw data",
    ),
) -> None:
    """Download C-MAPSS dataset."""
    from aeropulse.io.download import download_cmapss

    console.print("[bold blue]Downloading C-MAPSS dataset...[/bold blue]")
    try:
        download_cmapss(output_dir)
        console.print("[bold green]✓ Download complete![/bold green]")
    except Exception as e:
        console.print(f"[bold red]✗ Download failed: {e}[/bold red]")
        raise typer.Exit(1)


@data_app.command("validate")
def data_validate(
    data_dir: Path = typer.Option(
        settings.data_dir / "raw",
        help="Directory containing raw data",
    ),
) -> None:
    """Validate C-MAPSS dataset."""
    from aeropulse.io.validate import validate_cmapss

    console.print("[bold blue]Validating C-MAPSS dataset...[/bold blue]")
    try:
        validate_cmapss(data_dir)
        console.print("[bold green]✓ Validation passed![/bold green]")
    except Exception as e:
        console.print(f"[bold red]✗ Validation failed: {e}[/bold red]")
        raise typer.Exit(1)


@app.command("train")
def train(
    subset: str = typer.Option("FD001", help="Dataset subset (FD001-FD004)"),
    fast: bool = typer.Option(False, help="Use fast profile for quick training"),
    config: str = typer.Option("default", help="Config file name"),
) -> None:
    """Train models on specified subset."""
    console.print(f"[bold blue]Training on {subset}...[/bold blue]")
    console.print("[yellow]Training implementation pending[/yellow]")


@app.command("evaluate")
def evaluate(
    subset: Optional[str] = typer.Option(None, help="Dataset subset (None = all)"),
) -> None:
    """Evaluate trained models."""
    console.print("[bold blue]Evaluating models...[/bold blue]")
    console.print("[yellow]Evaluation implementation pending[/yellow]")


@app.command("backtest")
def backtest() -> None:
    """Run cost model backtest."""
    console.print("[bold blue]Running backtest...[/bold blue]")
    console.print("[yellow]Backtest implementation pending[/yellow]")


@app.command("serve")
def serve(
    host: str = typer.Option(settings.api_host, help="API host"),
    port: int = typer.Option(settings.api_port, help="API port"),
) -> None:
    """Start API server."""
    import uvicorn

    console.print(f"[bold blue]Starting API server on {host}:{port}...[/bold blue]")
    uvicorn.run("aeropulse.serving.api:app", host=host, port=port, reload=False)


@app.command("replay")
def replay(
    subset: Optional[str] = typer.Option(None, help="Dataset subset (None = all)"),
    speed: int = typer.Option(20, help="Playback speed (cycles/sec)"),
) -> None:
    """Start telemetry replay engine."""
    console.print(f"[bold blue]Starting replay at {speed}x speed...[/bold blue]")
    console.print("[yellow]Replay implementation pending[/yellow]")


@app.command("report")
def report() -> None:
    """Generate evaluation reports."""
    console.print("[bold blue]Generating reports...[/bold blue]")
    console.print("[yellow]Report generation implementation pending[/yellow]")


if __name__ == "__main__":
    app()
