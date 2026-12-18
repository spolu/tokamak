"""Build the standalone sender for the remaining raw archives, not an extraction roster."""

from pathlib import Path

from e0 import manifest, upload

IDS = Path("results/E0/remaining-run-ids.txt")


def remaining(ids=IDS):
    rows = manifest.runs()
    sizes = {r["id"]: r["listed_bytes"] for r in rows if r["id"] not in upload.RUNS}
    if list(sizes) != ids.read_text().splitlines() or len(sizes) != 208:
        raise ValueError("Expected the exact complement of the first 48 uploads")
    if sum(sizes.values()) != 62_937_624_654_848 or max(sizes.values()) > 1000 * upload.PART:
        raise ValueError("Unexpected archive sizes")
    return sizes


def sender():
    """Keep the original transfer logic; each process opens only its own small ticket."""
    template = Path(upload.__file__).read_text()
    start = template.index("RUNS = {")
    end = template.index("\n}", start)
    roster = "RUNS = {" + "".join(f'\n    "{sid}": {size:_},' for sid, size in remaining().items())
    path = 'Path(__file__).resolve().with_name("upload.ticket.gz")'
    if template.count(path) != 1:
        raise ValueError("Uploader ticket lookup changed")
    return (template[:start] + roster + template[end:]).replace(
        path, 'Path(__file__).resolve().with_name("tickets") / f"{sid}.ticket.gz"'
    )
