"""Fetch the listed Kitt Peak magnetograms, one at a time, and zip them.

    python3 get_kitt_peak.py          part 1: 80 files, about 240 MB -> kitt_peak_part1.zip
    python3 get_kitt_peak.py 2        part 2: 84 files, about 250 MB -> kitt_peak_part2.zip
    python3 get_kitt_peak.py --contact you@example.org        also tells the observatory whom to write to

For a person to start and watch on their own computer. The site's robots.txt asks all programs to stay out: that is a request, and whoever starts this decides
to make an exception for this short list. It therefore
- asks only for the numbered folder pages, to see which folder holds which listed file, and for the listed files; it follows no link;
- asks for one thing at a time, with a pause of 5 seconds after each;
- says openly that it is a script;
- stops at the first refusal and does not try again by itself.
Start it again to go on where it stopped: what is there already is not fetched twice. Needs Python 3.8 or later and curl, which every Mac has.

Credit: "NSO/Kitt Peak data used here are produced cooperatively by NSF/NOAO, NASA/GSFC, and NOAA/SEL."
"""
import argparse
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SITE = "https://nispdata.nso.edu/ftp/512_cdrom/"
FOLDERS = range(1, 45)
PAUSE = 5  # seconds after every request
HERE = Path(__file__).resolve().parent / "kitt_peak_files"
DAYS = {
    1: """
        740812 740914 751004 751104 761230 770124 770417 770517 770903 771230 780218 780516 780708 780902
        781130 790122 790415 790610 790902 790920 800124 800318 800607 800927 801026 810215 810321 810803
        810830 811214 820117 820408 820511 820806 820926 821121 830213 830313 830604 831120 840311 840408
        840729 840829 841209 850429 850604 850825 851020 860112 860306 860822 861211 870104 870430 870626
        870920 871017 880205 880306 880627 880818 881112 881211 890305 890401 890625 890821 891014 900107
        900204 900528 900624 901014 901208 910303 910429 910721 911208 920102
    """,
    2: """
        750303 750518 751229 760130 770219 770315 770612 770805 771027 771130 780123 780319 780609 780806
        781029 781224 790314 790515 790707 790806 791224 800222 800512 800901 801222 810118 810411 810609
        810926 811121 820213 820310 820606 820704 820831 821024 821215 830115 830410 830510 831022 831214
        840503 840602 840923 841022 850210 850301 850701 850720 851115 851215 860205 860405 861021 861119
        870307 870406 870725 870824 871116 880110 880504 880529 880918 881016 890109 890204 890502 890528
        890723 890915 891111 891209 900306 900429 900818 901110 910109 910203 910526 911111 920229 920330
    """,
}


def stop(why):
    sys.exit(f"\nStopped: {why}\nNothing is lost. What was fetched is in {HERE}")


def ask(url, to, agent):
    """One request, no redirect, no second try. True if it came, False if the site has no such page."""
    part = to.with_name(to.name + ".part")
    r = subprocess.run(["curl", "-q", "-sS", "--proto", "=" + SITE.split(":")[0], "--connect-timeout", "30", "--max-time", "600", "-A", agent, "-o", str(part), "-w", "%{http_code}", url],
                       capture_output=True, text=True, check=False)
    time.sleep(PAUSE)
    code = r.stdout.strip()[-3:]
    if r.returncode:
        part.unlink() if part.exists() else None
        stop(f"the connection failed ({r.stderr.strip()}). Start the script again later to go on.")
    if code == "200":
        part.replace(to)
        return True
    part.unlink() if part.exists() else None
    if code == "404":
        return False
    stop(f"the site answered {code} to {url}. If that is a refusal (403, 429 or 503), please leave it at that and tell Claude.")


def main():
    p = argparse.ArgumentParser(description="Fetch the listed Kitt Peak magnetograms, one at a time, and zip them.")
    p.add_argument("part", nargs="?", type=int, choices=sorted(DAYS), default=1, help="1 (default) or 2")
    p.add_argument("--contact", default="", help="an address the observatory can write to, sent with each request; left out if you give none")
    a = p.parse_args()
    if not a.contact.isprintable():
        p.error("--contact holds a character that cannot be sent")
    names = [f"{d}MA.Z" for d in DAYS[a.part].split()]
    agent = "kitt-peak-file-list/1.0 (Python script started by hand; fetches a short list of files, one at a time" + (f"; contact: {a.contact}" if a.contact else "") + ")"
    HERE.mkdir(exist_ok=True)
    seen = HERE / "folders.json"  # folder -> the MA.Z files on its page, so that no page is read twice
    pages = json.loads(seen.read_text()) if seen.exists() else {}
    left = [n for n in names if not (HERE / n).exists()]
    print(f"Part {a.part}: {len(names)} files, {len(names) - len(left)} already here. Saving to {HERE}\nPress Control-C to stop at any time.", flush=True)
    for k in map(str, FOLDERS):
        if not left:
            break
        if k not in pages:
            page = HERE / "page.html"
            found = re.findall(r'href="(\d{6}MA\.Z)"', page.read_text("latin1")) if ask(f"{SITE}512_{k}/", page, agent) else []
            if page.exists():
                page.unlink()
                if not found:
                    stop(f"the page of folder {k} is not the list of files that was expected.")
            pages[k] = sorted(set(found))
            seen.write_text(json.dumps(pages))
        here = [n for n in left if n in pages[k]]
        print(f"Folder {k} of {len(FOLDERS)}: {len(here)} listed file{'' if len(here) == 1 else 's'}", flush=True)
        for n in here:
            f = HERE / n
            if not ask(f"{SITE}512_{k}/{n}", f, agent):
                print(f"  {n} is on the page but not there, skipped", flush=True)
                continue
            with f.open("rb") as h:
                start = h.read(2)
            if start != b"\x1f\x9d":  # how every .Z file begins
                f.unlink()
                stop(f"{n} did not come as a .Z file; the site may have sent a message instead.")
            left.remove(n)
            print(f"  {n}  {f.stat().st_size / 1e6:.1f} MB   ({len(names) - len(left)} of {len(names)})", flush=True)
    z = HERE.parent / f"kitt_peak_part{a.part}.zip"
    with zipfile.ZipFile(z, "w") as h:  # stored as they are: they are compressed already
        for n in names:
            if (HERE / n).exists():
                h.write(HERE / n, n)
    print(f"\nDone: {len(names) - len(left)} of {len(names)} files. Drop this file in the project thread:\n{z}")
    if left:
        print("Not found: " + " ".join(left))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        stop("you pressed Control-C. Start the script again to go on.")
