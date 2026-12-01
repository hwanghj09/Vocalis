import argparse
import json
from pathlib import Path

from .app import LIMIT, analyze_audio


def main():
    parser = argparse.ArgumentParser(description="Analyze local audio with Praat and SciPy.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--seconds", type=int, choices=[5, 10, 20, 40, 60], default=20)
    args = parser.parse_args()
    try:
        if args.file.stat().st_size > LIMIT:
            raise ValueError("Audio exceeds 64 MiB.")
        result = analyze_audio(args.file.read_bytes(), args.seconds)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
