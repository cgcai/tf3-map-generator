"""Extract the game's text assets (Lua, Teal, .mdl, JSON, txt) for reading.

TF3 keeps its scripts and configs in .zip archives under base/, dlcs/ and
mods/ of the install. This copies the text files out, read-only on the game
side, into out/game_files/<archive path without .zip>/... so they can be
grepped. Paths over Windows' limit go to out/game_files/_long/ with a map
in _longmap.txt.

usage: python tools/extract_game_files.py [--game DIR] [--out DIR]
"""
import argparse
import hashlib
import os
import zipfile

GAME = r"C:\Program Files (x86)\Steam\steamapps\common\Transport Fever 3"
EXTS = {".lua", ".tl", ".mdl", ".json", ".txt", ".py"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--game", default=GAME)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "out", "game_files"))
    a = ap.parse_args()
    dst = os.path.abspath(a.out)
    os.makedirs(dst, exist_ok=True)
    n = size = 0
    with open(os.path.join(dst, "_longmap.txt"), "w", encoding="utf-8") as longmap:
        for root in ("base", "dlcs", "mods"):
            for dp, _, files in os.walk(os.path.join(a.game, root)):
                for f in files:
                    if not f.lower().endswith(".zip"):
                        continue
                    p = os.path.join(dp, f)
                    rel = os.path.relpath(p, a.game)[:-4]
                    try:
                        z = zipfile.ZipFile(p)
                    except zipfile.BadZipFile as e:
                        print("skip", p, e)
                        continue
                    with z:
                        for i in z.infolist():
                            if os.path.splitext(i.filename)[1].lower() not in EXTS or i.file_size > 20_000_000:
                                continue
                            out = os.path.join(dst, rel, i.filename.replace("/", os.sep))
                            if len(out) > 240:
                                h = hashlib.md5(out.encode()).hexdigest()[:10]
                                short = os.path.join(dst, "_long", h + "_" + os.path.basename(out))
                                longmap.write(f"{short}|{rel}|{i.filename}\n")
                                out = short
                            os.makedirs(os.path.dirname(out), exist_ok=True)
                            with open(out, "wb") as fo:
                                fo.write(z.read(i))
                            n += 1
                            size += i.file_size
    print(f"{n} files, {size / 1e6:.0f} MB -> {dst}")


if __name__ == "__main__":
    main()
