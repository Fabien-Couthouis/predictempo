"""Automated download and caching of public RTE 2026-2027 PP/Tempo and CRE 2026-189 files."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import requests

from predictempo.data.paths import RAW_DIR

DEFAULT_RTE_RAW_DIR = RAW_DIR / "rte"

RTE_PUBLIC_DOCUMENTS: tuple[dict[str, str], ...] = (
    {
        "key": "rte_pp_method_pdf",
        "filename": "note_design_pp_new-mkp_vpublication-2026-09-16.pdf",
        "url": "https://www.services-rte.com/files/live/sites/services-rte/files/note_design_pp_new-mkp_vpublication-2026-09-16.pdf",
        "magic": "%PDF-",
        "description": "RTE Méthode de sélection des jours Période de Pointe (PP) - Bellman DP, courbe guide, tunnels, seuil_ajusté",
    },
    {
        "key": "rte_tempo_method_pdf",
        "filename": "methode_selection_couleurtempo_2026-11-18.pdf",
        "url": "https://www.services-rte.com/files/live/sites/services-rte/files/methode_selection_couleurtempo_2026-11-18.pdf",
        "magic": "%PDF-",
        "description": "RTE Signal TEMPO Méthode de sélection des couleurs (alignement jours rouges = jours PP)",
    },
    {
        "key": "cre_deliberation_2026_189_pdf",
        "filename": "261021_2026-189_algorithme_de_tirage_jours_Tempo.pdf",
        "url": "https://www.cre.fr/fileadmin/Documents/Deliberations/2026/261021_2026-189_algorithme_de_tirage_jours_Tempo.pdf",
        "magic": "%PDF-",
        "description": "CRE Délibération n°2026-189 du 21 octobre 2026 (alignement PP, exclusion 24 et 31 décembre)",
    },
    {
        "key": "rte_tempoblanc_xlsx",
        "filename": "tableauseuils_tempoblanc_2627.xlsx",
        "url": "https://www.services-rte.com/files/live/sites/services-rte/files/tableauseuils_tempoblanc_2627.xlsx",
        "magic": "PK",
        "description": "RTE Tableau des seuils Tempo Blanc 2026-2027 (format officiel double-entrée)",
    },
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download_rte_documents(
    output_dir: Path | str = DEFAULT_RTE_RAW_DIR,
    force: bool = False,
    timeout: int = 30,
) -> dict[str, Any]:
    """Download public RTE & CRE 2026-2027 documents into `data/raw/rte/`."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict[str, Any]] = []

    for doc in RTE_PUBLIC_DOCUMENTS:
        dest = target_dir / doc["filename"]
        magic = doc["magic"].encode("ascii")

        if dest.exists() and dest.stat().st_size > 0 and not force:
            raw_bytes = dest.read_bytes()
            if not raw_bytes.startswith(magic):
                raise ValueError(f"Cached file {dest} failed magic header check ({doc['magic']})")
        else:
            resp = requests.get(
                doc["url"],
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=timeout,
            )
            resp.raise_for_status()
            raw_bytes = resp.content
            if len(raw_bytes) == 0 or not raw_bytes.startswith(magic):
                raise ValueError(
                    f"Downloaded content from {doc['url']} is empty or invalid (expected {doc['magic']})"
                )
            dest.write_bytes(raw_bytes)

        manifest_entries.append(
            {
                "key": doc["key"],
                "filename": doc["filename"],
                "url": doc["url"],
                "bytes": len(raw_bytes),
                "sha256": _sha256_bytes(raw_bytes),
                "description": doc["description"],
            }
        )

    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "documents": manifest_entries,
        "optional_authenticated_pp_xlsx": str(target_dir / "tableauseuils_pp_2627.xlsx"),
    }
    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download public RTE 2026-2027 and CRE 2026-189 files.")
    parser.add_argument("--force", action="store_true", help="Re-download files even if cached.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RTE_RAW_DIR)
    args = parser.parse_args(argv)

    manifest = download_rte_documents(output_dir=args.output_dir, force=args.force)
    for item in manifest["documents"]:
        print(f"Cached {item['filename']} ({item['bytes']:,} bytes)")


if __name__ == "__main__":
    main()
