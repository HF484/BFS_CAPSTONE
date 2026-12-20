"""Tiny live model check: one text call + one embedding call.

Prints only OK or a sanitized error class -- never credentials or request
detail. Usage:

    GENAI_BACKEND=gemini .venv/bin/python scripts/check_model.py

Exit code 0 on success, 1 on failure.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

# Same .env loading mechanism the app uses (app.config), so the script
# runs from the project root with plain `python scripts/check_model.py`.
load_dotenv()

from app.genai.base import ModelStatus
from app.genai.factory import get_model


def main() -> int:
    try:
        model = get_model()
    except Exception as exc:
        print(f"config: ERROR {type(exc).__name__} {exc}")
        return 1

    ok = True

    try:
        text = model.generate("Reply with the single word: OK")
        if text.status == ModelStatus.OK:
            print(f"text ({text.model}): OK")
        else:
            ok = False
            print(f"text ({text.model}): ERROR {text.error}")
    except Exception as exc:
        print(f"text: ERROR {type(exc).__name__}")
        return 1

    try:
        emb = model.embed(["hello"])
        if emb.status == ModelStatus.OK and emb.vectors:
            print(f"embed ({emb.model}): OK dim={len(emb.vectors[0])}")
        else:
            ok = False
            print(f"embed ({emb.model}): ERROR {emb.error}")
    except Exception as exc:
        print(f"embed: ERROR {type(exc).__name__}")
        return 1

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
