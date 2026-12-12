
"""
Téléchargement et vérification des données brutes du projet.

Les fichiers sont enregistrés dans data/raw/ (ignoré par Git).
"""

import argparse
import csv
import io
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"

FRENCH_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "{name}_CSV.zip"
)
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"

FILES = [
    (
        FRENCH_URL.format(name="F-F_Research_Data_Factors_daily"),
        RAW_DIR / "fama_french" / "F-F_Research_Data_Factors_daily_CSV.zip",
        "zip",
    ),
    (
        FRENCH_URL.format(name="25_Portfolios_5x5_Daily"),
        RAW_DIR / "fama_french" / "25_Portfolios_5x5_Daily_CSV.zip",
        "zip",
    ),
    (
        FRED_URL.format(series="DGS10"),
        RAW_DIR / "fred" / "DGS10.csv",
        "csv",
    ),
    (
        FRED_URL.format(series="DGS3MO"),
        RAW_DIR / "fred" / "DGS3MO.csv",
        "csv",
    ),
]


def validate_content(content, file_type, destination):
    """Vérifie que le contenu téléchargé correspond au format attendu."""

    if not content:
        raise ValueError("Réponse vide.")

    if file_type == "zip":
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if archive.testzip() is not None:
                raise ValueError("Archive ZIP corrompue.")

            if not archive.namelist():
                raise ValueError("Archive ZIP vide.")

    elif file_type == "csv":
        text = content.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(text))

        rows = [row for row in reader if row]

        if len(rows) < 2:
            raise ValueError("Fichier CSV vide ou incomplet.")

        expected_column = destination.stem

        header = [col.strip() for col in rows[0]]

        if expected_column not in header:
            raise ValueError(
                f"Colonne {expected_column} absente du CSV. "
                "La réponse ne semble pas être le fichier attendu."
            )


def download(url, destination, file_type, timeout=120):
    """Télécharge, vérifie puis remplace atomiquement le fichier."""

    destination.parent.mkdir(parents=True, exist_ok=True)

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (market-regime-allocation)"}
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        content = response.read()

    validate_content(content, file_type, destination)

    temporary = destination.with_suffix(destination.suffix + ".part")

    try:
        temporary.write_bytes(content)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()

    return len(content)


def main():

    parser = argparse.ArgumentParser(
        description="Télécharge les données brutes dans data/raw/."
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Retélécharge même si le fichier existe déjà."
    )

    args = parser.parse_args()

    failures = 0

    for url, destination, file_type in FILES:

        relative = destination.relative_to(ROOT)

        if destination.exists() and not args.force:
            try:
                validate_content(
                    destination.read_bytes(),
                    file_type,
                    destination
                )
                print(f"[déjà présent, vérifié] {relative}")
                continue

            except (OSError, ValueError, zipfile.BadZipFile, UnicodeError) as error:
                print(f"[fichier invalide] {relative} : {error}")
                print("Nouveau téléchargement nécessaire.")

        try:
            size = download(url, destination, file_type)

            print(
                f"[téléchargé et vérifié] {relative} "
                f"({size / 1024:.0f} Ko)"
            )

        except (
            urllib.error.URLError,
            OSError,
            ValueError,
            zipfile.BadZipFile,
            UnicodeError
        ) as error:

            failures += 1

            print(
                f"[ÉCHEC] {relative} : {error}",
                file=sys.stderr
            )

            print(f"Source : {url}", file=sys.stderr)

    if failures:
        print(
            f"\n{failures} fichier(s) non téléchargé(s). "
            "Vérifiez votre connexion ou téléchargez-les manuellement.",
            file=sys.stderr
        )
        sys.exit(1)

    print("\nToutes les données brutes sont disponibles et vérifiées.")
    print("Répertoire :", RAW_DIR)


if __name__ == "__main__":
    main()
