"""Запустить вычислительный пример непосредственно из исходника препринта."""
from pathlib import Path
import re

source = Path(__file__).resolve().parents[1] / "research" / "laboratory_preprint.tex"
text = source.read_text(encoding="utf-8")
matches = re.findall(r"\\begin\{lstlisting\}[^\n]*\n(.*?)\\end\{lstlisting\}", text, re.S)
if len(matches) != 1:
    raise RuntimeError(f"Ожидался один листинг, найдено: {len(matches)}")
if not __debug__:
    raise RuntimeError("Запустите Python без флага -O: для проверки нужны assert")
exec(compile(matches[0], str(source), "exec"), {"__name__": "__preprint_check__"})
print("Проверки вычислительного примера из препринта пройдены.")
