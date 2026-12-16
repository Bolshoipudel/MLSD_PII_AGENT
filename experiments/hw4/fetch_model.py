import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


def fetch_model(directory=Path("models/guard-uni")):
    protocol = json.loads(Path("experiments/hw3/protocol.json").read_text(encoding="utf-8"))
    config = json.loads(Path("src/pii_improver/detector/config.json").read_text(encoding="utf-8"))
    model = config["guard"]["model"]
    revision = protocol["base_checkpoint"]
    for name, expected in protocol["base_files_sha256"].items():
        target = directory / name
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Загружаем {name}")
        url = f"https://huggingface.co/{model}/resolve/{revision}/{name}"
        with TemporaryDirectory(dir=target.parent) as tmp:
            path = Path(tmp) / target.name
            digest = hashlib.sha256()
            with urlopen(url, timeout=120) as response, path.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    stream.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Контрольная сумма {name} не совпадает с манифестом ДЗ №3")
            path.replace(target)


if __name__ == "__main__":
    directory = Path("models/guard-uni")
    directory.mkdir(parents=True, exist_ok=True)
    if os.geteuid() == 0:
        # В Linux каталог на хосте может принадлежать пользователю, запустившему Compose.
        owner = directory.stat()
        os.setgid(owner.st_gid)
        os.setuid(owner.st_uid)
    fetch_model(directory)
