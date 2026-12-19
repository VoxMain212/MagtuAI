"""Local deployment of the existing MagtuAI entry points (stdlib only)."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MANIFEST = ROOT / "contracts" / "manifest.v1.json"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def run(*args, allow_vk_token=False):
    env = os.environ.copy()
    if not allow_vk_token:
        env.pop("VK_GROUP_TOKEN", None)
    return subprocess.run(args, cwd=ROOT, check=True, env=env)


def check_vk_config():
    run(PYTHON, "-I", "-c", "import sys\nfrom magtuai.vk import VkConfig\n"
        "try: VkConfig.from_env()\nexcept ValueError as exc: sys.exit(str(exc))",
        allow_vk_token=True)
    print("VK: локальные параметры заполнены; доступ к API не проверялся.", flush=True)


def check_install():
    if not PYTHON.is_file():
        raise ValueError("Сначала выполните bootstrap.")
    run(PYTHON, "-I", "-c", "import sys, magtuai; assert sys.version_info >= (3, 12)")


def check_model(manifest, *, warmup=False):
    host = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    addr = urlsplit(host)
    if (addr.scheme != "http" or addr.hostname not in {"127.0.0.1", "localhost"}
            or addr.username is not None or addr.password is not None
            or addr.path not in {"", "/"} or addr.query or addr.fragment):
        raise ValueError("OLLAMA_BASE_URL должен быть локальным HTTP-адресом.")
    model = os.getenv("OLLAMA_MODEL", manifest["defaults"]["model"])
    timeout = float(os.getenv("ANSWER_TIMEOUT_SECONDS",
                              manifest["defaults"]["answer_timeout_seconds"]))
    if not 0 < timeout <= 600:
        raise ValueError("ANSWER_TIMEOUT_SECONDS должен быть больше 0 и не больше 600.")
    client = build_opener(ProxyHandler({}), NoRedirect())
    try:
        with client.open(host.rstrip("/") + "/api/tags", timeout=5) as response:
            tags = json.load(response)
    except (OSError, ValueError):
        raise ValueError("Локальный Ollama недоступен. Запустите Ollama и повторите.") from None
    models = tags.get("models", []) if isinstance(tags, dict) else []
    if not isinstance(models, list) or not any(
            isinstance(item, dict) and (item.get("name") == model or item.get("model") == model)
            for item in models):
        raise ValueError("Настроенная модель не найдена в Ollama. Установите её отдельно.")
    print("Ollama: настроенная модель присутствует.", flush=True)
    if warmup:
        payload = {"model": model, "messages": [], "stream": False, "keep_alive": "10m",
                   "options": {"num_gpu": 0, "num_ctx": manifest["defaults"]["model_context_tokens"]}}
        request = Request(host.rstrip("/") + "/api/chat", json.dumps(payload).encode(),
                          {"Content-Type": "application/json"})
        with client.open(request, timeout=timeout) as response:
            result = json.load(response)
        if (not isinstance(result, dict) or result.get("done") is not True
                or result.get("model") != model):
            raise ValueError("Ollama не подтвердила загрузку выбранной модели.")
        print("Модель загружена в память для показа.", flush=True)


def check_kb(manifest):
    paths = manifest["paths"]
    source_dir = ROOT / os.getenv("KB_DIR", str(Path(paths["sources"]).parent))
    for key in ("sources", "chunks"):
        if not (source_dir / Path(paths[key]).name).is_file():
            raise ValueError(f"Не найден файл базы знаний: {Path(paths[key]).name}.")


def check_index():
    # Reuse the actual loader, including digest validation; do not generate.
    run(PYTHON, "-I", "-c", "from magtuai.application import load_index,index_path;"
        "from magtuai.contracts import Contracts,default_directory;"
        "c=Contracts(default_directory()); load_index(index_path(c))")


def main():
    parser = argparse.ArgumentParser(description="Локальный запуск MagtuAI")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("bootstrap", help="Создать .venv и установить пакет")
    doctor = commands.add_parser("doctor", help="Проверить среду")
    doctor.add_argument("--fixture", action="store_true", help="Не требовать индекс")
    doctor.add_argument("--vk", action="store_true", help="Проверить настройки VK без сети VK")
    doctor.add_argument("--warmup", action="store_true", help="Загрузить локальную модель в память перед показом")
    index = commands.add_parser("index", help="Собрать индекс")
    index.add_argument("--as-of", metavar="YYYY-MM-DD")
    api = commands.add_parser("api", help="Запустить API на loopback")
    api.add_argument("--fixture", action="store_true")
    vk = commands.add_parser("vk", help="Проверить VK-адаптер без сети VK")
    vk.add_argument("--live", action="store_true", help="Явно подключить реальное сообщество")
    vk.add_argument("--fixture", action="store_true", help="Учебный пример, в том числе в live")
    for command in (doctor, api, vk):
        command.add_argument("--snapshot", action="store_true",
                             help="Сверить установленный индекс с паспортом knowledge/snapshot.json")
    args = parser.parse_args()
    if getattr(args, "snapshot", False) and (args.fixture or (args.command == "vk" and not args.live)):
        parser.error("--snapshot требует режим с реальным индексом")
    try:
        if sys.version_info < (3, 12):
            raise ValueError("Нужен Python 3.12 или новее.")
        if args.command == "bootstrap":
            if not PYTHON.is_file():
                run(sys.executable, "-I", "-m", "venv", ROOT / ".venv")
            run(PYTHON, "-I", "-c", "import sys; assert sys.version_info >= (3, 12)")
            run(PYTHON, "-I", "-m", "pip", "install", "--no-cache-dir", ".")
            check_install()
            print("MagtuAI установлен.", flush=True)
            return 0
        check_install()
        live = args.command == "vk" and args.live
        if live or (args.command == "doctor" and args.vk):
            check_vk_config()
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if args.command == "index":
            check_kb(manifest)
            argv = ["index", "build"]
            if args.as_of:
                argv.extend(["--as-of", args.as_of])
        else:
            check_model(manifest, warmup=args.command == "doctor" and args.warmup)
            fixture = args.fixture or (args.command == "vk" and not args.live)
            if args.snapshot:
                run(PYTHON, "-I", ROOT / "scripts" / "snapshot.py", "--check",
                    ROOT / "knowledge" / "snapshot.json", "--installed-index",
                    "--kb", os.getenv("KB_DIR", "knowledge"))
            elif not fixture:
                check_index()
            if args.command == "doctor":
                print("Проверка среды пройдена.", flush=True)
                return 0
            if args.command == "api":
                argv = ["api", "--mode", "ollama",
                        "--fixture-retrieval" if fixture else "--rag"]
            else:
                argv = ["run-vk", "--live" if args.live else "--offline", "--generator", "ollama"]
                if fixture:
                    argv.append("--fixture")
        if live:
            run(PYTHON, "-I", "-m", "magtuai", *argv, allow_vk_token=True)
        else:
            run(PYTHON, "-I", "-m", "magtuai", *argv)
        return 0
    except KeyboardInterrupt:
        return 130
    except subprocess.CalledProcessError as exc:
        print("Команда завершилась с ошибкой.", file=sys.stderr)
        return exc.returncode if exc.returncode > 0 else 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
