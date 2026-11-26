"""Independent Wikipedia universe snapshots; no hard-coded constituents."""
import re
from html.parser import HTMLParser

from ..config import CONFIG, ResearchConfig
from ..paths import owned_output_path
from .http import HttpClient, NetworkDisabledError
from .storage import CacheValidationError, fingerprint, read_json, utc_now, validate_timestamp, write_json

UNIVERSE_SCHEMA_VERSION = 1


def normalize_symbol(symbol: str) -> str:
    """Polygon share classes retain dots (BRK.B), unlike Yahoo's BRK-B alias."""
    if not isinstance(symbol, str):
        raise ValueError("Provider ticker must be a string.")
    value = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]+(?:[.\-][A-Z0-9]+)*", value):
        raise ValueError("Invalid provider ticker symbol.")
    return value


class _Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self.table = None
        self.row = None
        self.cell = None
        self.in_sup = False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.table = []
        elif tag == "tr" and self.table is not None:
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = []
        elif tag == "sup":
            self.in_sup = True
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_data(self, data):
        if self.cell is not None and not self.in_sup:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "sup":
            self.in_sup = False
        elif tag in ("td", "th") and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.table.append(self.row)
            self.row = None
        elif tag == "table" and self.table is not None:
            self.tables.append(self.table)
            self.table = None


def parse_sp500_table(html: str) -> list[dict]:
    parser = _Tables()
    parser.feed(html)
    required = {"Symbol", "Security", "GICS Sector"}
    for table in parser.tables:
        if not table or not required.issubset(table[0]):
            continue
        records = []
        for cells in table[1:]:
            if len(cells) != len(table[0]):
                raise ValueError("Wikipedia constituent row has an unexpected shape.")
            raw = dict(zip(table[0], cells))
            records.append({
                "ticker": normalize_symbol(raw["Symbol"]),
                "wikipedia_symbol": raw["Symbol"],
                "company_name": raw["Security"],
                "gics_sector": raw["GICS Sector"],
                "metadata": {k: v for k, v in raw.items() if k not in required},
            })
        validate_universe(records)
        return records
    raise ValueError("Wikipedia constituent table with required headers was not found.")


def validate_universe(records: list[dict]) -> None:
    if not records:
        raise ValueError("Universe is empty.")
    seen = set()
    for row in records:
        ticker = normalize_symbol(row.get("ticker"))
        if ticker != row["ticker"] or ticker in seen:
            raise ValueError("Universe contains duplicate or noncanonical tickers.")
        if not row.get("wikipedia_symbol") or not row.get("company_name") or not row.get("gics_sector"):
            raise ValueError("Universe has missing required metadata.")
        if normalize_symbol(row["wikipedia_symbol"]) != ticker:
            raise ValueError("Wikipedia/provider symbol mismatch.")
        seen.add(ticker)


def download_sp500_universe(config: ResearchConfig = CONFIG, *, client=None) -> dict:
    if not config.allow_network:
        raise NetworkDisabledError("Universe download requires explicitly enabled network access.")
    html = (client or HttpClient(config)).get(config.universe_source, as_json=False)
    records = parse_sp500_table(html)
    return {"schema_version": UNIVERSE_SCHEMA_VERSION, "source": config.universe_source,
            "retrieved_at": utc_now(), "current_constituents": True,
            "records": records, "records_sha256": fingerprint(records)}


def load_universe(config: ResearchConfig = CONFIG, *, refresh: bool = False, client=None,
                  cache_dir: str = "datasets/reference") -> dict:
    """Reuse latest valid snapshot; refresh saves a new immutable dated snapshot."""
    pointer = f"{cache_dir}/sp500_latest.json"
    owned_output_path(pointer)  # Reject an unsafe cache destination before network IO.
    if not refresh and config.prefer_local_cache and owned_output_path(pointer).exists():
        try:
            info = read_json(pointer)
            # Only a basename is accepted; pointers cannot escape the snapshot directory.
            name = info["snapshot"]
            if not re.fullmatch(r"sp500_[0-9a-f]{64}\.json", name):
                raise ValueError("Invalid universe snapshot pointer.")
            snapshot = read_json(f"{cache_dir}/{name}")
            if snapshot["schema_version"] != UNIVERSE_SCHEMA_VERSION or snapshot["source"] != config.universe_source:
                raise ValueError("Universe source/schema mismatch.")
            validate_timestamp(snapshot["retrieved_at"])
            validate_universe(snapshot["records"])
            if fingerprint(snapshot["records"]) != snapshot["records_sha256"]:
                raise ValueError("Universe checksum mismatch.")
            return snapshot
        except (ValueError, KeyError, TypeError, OSError):
            raise CacheValidationError("Universe cache is invalid; explicitly refresh with network enabled.") from None
    if not config.allow_network:
        raise NetworkDisabledError("No reusable universe snapshot (or refresh requested); network is disabled.")
    snapshot = download_sp500_universe(config, client=client)
    name = f"sp500_{fingerprint(snapshot)}.json"
    write_json(f"{cache_dir}/{name}", snapshot)
    write_json(pointer, {"snapshot": name})
    return snapshot
