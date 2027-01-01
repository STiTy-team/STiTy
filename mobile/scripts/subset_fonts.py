import shutil
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

MOBILE = Path(__file__).resolve().parent.parent
SOURCE = MOBILE / "assets/fonts"
OUTPUT = MOBILE / "public/fonts"
LICENSE = "Pretendard-LICENSE.txt"


def common_hangul() -> set[int]:
    rows = range(0xB0, 0xC9)
    cells = range(0xA1, 0xFF)
    return {ord(bytes([row, cell]).decode("euc_kr")) for row in rows for cell in cells}


COMMON = (
    common_hangul()
    | set(range(0x20, 0x7F))
    | set(range(0xA0, 0x180))
    | set(range(0x2000, 0x2070))
    | set(range(0x3000, 0x3040))
    | set(range(0x3131, 0x3164))
    | set(map(ord, "₩€™←↑→↓−●✓"))
)


def write_subset(source: Path, name: str, characters: set[int]) -> None:
    options = subset.Options(layout_features=["*"], flavor="woff")
    font = subset.load_font(source, options)
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=characters)
    subsetter.subset(font)
    target = OUTPUT / f"{source.stem}-{name}.woff"
    subset.save_font(font, target, options)
    print(f"{target.name}: {target.stat().st_size // 1024} KB")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(SOURCE / LICENSE, OUTPUT / LICENSE)
    for source in sorted(SOURCE.glob("*.otf")):
        characters = set(TTFont(source).getBestCmap())
        write_subset(source, "common", characters & COMMON)
        write_subset(source, "rest", characters - COMMON)


if __name__ == "__main__":
    main()
