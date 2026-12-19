from pathlib import Path

LOCAL = (Path(__file__).resolve().parents[1] / "local-assets.json").is_file()
ART = not LOCAL or (Path(__file__).resolve().parent / "models/items23.npz").is_file()
STORAGE = (
    ("AuctionViewerIcons" if ART else "AuctionViewerLocal")
    if LOCAL
    else "AuctionViewerStandalone"
)
