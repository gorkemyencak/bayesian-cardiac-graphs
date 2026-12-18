""" Download and check the cardiac surgery benchmark without preprocessing it """

from hashlib import md5
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests


class ZenodoSource:
    """ Describe a versioned dataset and its codebook with read-only properties """
    def __init__(
            self,
            record_id: int,
            data_file: str,
            data_md5: str,
            codebook_file: str,
            codebook_md5: str,
            shape: tuple[int, int],
            outcome: str
    ) -> None:
        # private attributes
        self._record_id = record_id
        self._data_file = data_file
        self._data_md5 = data_md5
        self._codebook_file = codebook_file
        self._codebook_md5 = codebook_md5
        self._shape = shape
        self._outcome = outcome

    # reading private attributes of the class, no setter allowed for private attributes
    @property
    def record_id(self) -> int:
        return self._record_id

    @property
    def data_file(self) -> str:
        return self._data_file

    @property
    def data_md5(self) -> str:
        return self._data_md5

    @property
    def codebook_file(self) -> str:
        return self._codebook_file

    @property
    def codebook_md5(self) -> str:
        return self._codebook_md5

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def outcome(self) -> str:
        return self._outcome

# Cardiac Surgery external validation study, v1. https://doi.org/10.5281/zenodo.19153030
CARDIAC_SURGERY_V1 = ZenodoSource(
    record_id = 19153030,
    data_file = 'MederiScore_ExternalValidation_Dataset_v1.csv',
    data_md5 = '1a80bdd32b6dbbfc91906dbca9544e5c',
    codebook_file = 'MederiScore_ExternalValidation_Codebook_v1.csv',
    codebook_md5 = '16c1706839bb20e58a2edf0afc1c8dd2',
    shape = (1486, 50),
    outcome = 'inhospital_death'
)

# resolve paths and request a CSV
def _default_raw_dir() -> Path:
    """ Use the same ignored location from the project root and from notebooks """
    here = Path.cwd()

    for root in (here, *here.parents):
        package = root / "src/cardiac_graphs"

        if (root / "pyproject.toml").is_file() and package.is_dir():
            return root / "data/raw"

    raise FileNotFoundError(
        "Run inside the cardiac_graphs project or pass raw_dir."
    )

def _checksum(contents: bytes) -> str:
    """ Zenodo published MD5 for file integrity """
    return md5(
        string = contents,
        usedforsecurity = False
    ).hexdigest()

def _request_csv(url: str) -> bytes:
    """ Fetch one small CSV with separate connection and read timeouts """
    response = requests.get(
        url = url,
        params = {
            'download': '1'
        },
        # 20 secs to connect, 30 secs of inactivity while reading
        timeout = (20, 30)
    )

    response.raise_for_status()

    return response.content

class CardiacSurgeryLoader:
    """ Cache raw CSVs by source version and load the two tables together """
    def __init__(
            self,
            raw_dir: str | Path | None = None,
            *,
            source: ZenodoSource = CARDIAC_SURGERY_V1
    ) -> None:
        # attributes
        self.source = source
        root = (
            _default_raw_dir()
            if raw_dir is None
            else Path(raw_dir)
        )
        self.directory = root / "cardiac_surgery" / f"zennodo-{source.record_id}"

    def _fetch(
            self,
            remote_name: str,
            local_name: str,
            expected_md5: str
    ) -> Path:
        """ Downloading local or damaged files, return local path if the file is already stored """
        # define target path
        path = self.directory / local_name

        # reuse the local file when checksum matches expected md5
        if (
            path.is_file() and
            _checksum(contents = path.read_bytes()) == expected_md5
        ):
            return path

        # download a missing or damaged file
        url = f"https://zenodo.org/records/{self.source.record_id}/files/{remote_name}"

        try:
            contents = _request_csv(url = url)
        except requests.Timeout:
            # allow a single retry for a transient timeout
            contents = _request_csv(url = url)

        if _checksum(contents = contents) != expected_md5:
            raise ValueError(
                f"Checksum mismatch for {remote_name}. Download discarded."
            )

        # replace the file only after a complete, verified write
        with TemporaryDirectory(dir = self.directory) as temp_dir:
            staged = Path(temp_dir) / local_name
            staged.write_bytes(data = contents)
            staged.replace(target = path)

        return path

    def download(self) -> tuple[Path, Path]:
        """ Return the local paths, downloading only missing or damaged files """
        # ensure that directory is a valid path
        self.directory.mkdir(
            parents = True,
            exist_ok = True
        )

        source = self.source
        data = self._fetch(
            remote_name = source.data_file,
            local_name = 'procedures.csv',
            expected_md5 = source.data_md5
        )
        codebook = self._fetch(
            remote_name = source.codebook_file,
            local_name = 'codebook.csv',
            expected_md5 = source.codebook_md5
        )

        return data, codebook

    def load(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """ Return (procedures, codebook) after checking the published schema """
        # download data and codebook paths
        data_path, codebook_path = self.download()
        procedures = pd.read_csv(data_path)
        codebook = pd.read_csv(codebook_path)

        # ensure the procedures shape and the set of codebook columns to be in the expected order
        if procedures.shape != self.source.shape:
            raise ValueError(
                f"Expected {self.source.shape}, got {procedures.shape}."
            )
        if (
            'variable' not in codebook or
            not pd.Index(codebook['variable']).equals(procedures.columns)
        ):
            raise ValueError(
                "The codebook must list each data column once, in order."
            )

        # ensure the target column found in the data, and it only takes binary values
        outcome = self.source.outcome
        if (
            outcome not in procedures or
            not procedures[outcome].isin([0, 1]).all()
        ):
            raise ValueError(
                f"Expected a complete binary target column: {outcome}."
            )

        return procedures, codebook