"""More training hours for the magnetogram predictor: plage and near-limb regions (2026-12-22).

The filter magnetograms (NFI) near the limb are few, but the spectro-polarimeter (SP) mapped many regions while the
G band ran. ../solar_bright_points/sp_hours.py turns such a map into an hour (G-band frames taken while the slit
crossed the window, SP's own V amplitude as the measured V); calibrate.py amp puts that V on the scale of the others.

HOURS lists them: SP map -> role and group. A group is one region of the Sun, so hours that share a group with a
held-out hour never train the net that is tested on it. The new hours are training data only: folds.json, and so the
test, stays as it was (22 hours, 15 groups).

They are kept in their own registry (hours_extra.json), so that the bright-point scripts do not pick them up.

    python beyond_afm/solar_magnetograms/extra_hours.py fetch [--only sp_apr22 ...]
    python beyond_afm/solar_magnetograms/extra_hours.py register [--only ...]
    python beyond_afm/solar_magnetograms/pairs.py build --only sp_apr22 ...
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "solar_bright_points"))
import more_hours as MH  # noqa: E402

REG = HERE / "hours_extra.json"
# role: (SP raster, group)
HOURS = {
    # near the limb
    "sp_dec07": ("20071207_210105", "10978"), "sp_dec08": ("20071208_163910", "10978"), "sp_dec06": ("20071206_184505", "10978"),
    "sp_may15": ("20070515_170140", "may15"), "sp_may14": ("20070514_180751", "may15"), "sp_apr06": ("20070406_151605", "apr06"),
    "sp_dec26": ("20061226_130005", "dec27_jan01"), "sp_jan27": ("20070127_194006", "jan27_feb01"),
    # nearer disc centre: plage and spots on days without a usable filter magnetogram
    "sp_dec27": ("20061227_013506", "dec27_jan01"), "sp_dec28": ("20061228_111537", "dec27_jan01"),
    "sp_nov13": ("20061113_100005", "10923"), "sp_nov15": ("20061115_111006", "10923"),
    "sp_mar03": ("20070303_000905", "10944"), "sp_dec06c": ("20071206_160505", "2007-12-06"),
}
# big sunspot regions, one or more windows per map (active_hours.py): name -> (SP raster, group)
RASTERS = {
    "10930a": ("20061208_061114", "10930"), "10930b": ("20061209_070005", "10930"), "10930c": ("20061210_105507", "10930"),
    "10930d": ("20061212_035005", "10930"), "10930e": ("20061213_075005", "10930"), "10930f": ("20061214_050005", "10930"),
    "10953a": ("20070428_114007", "10953"), "10953b": ("20070429_112705", "10953"), "10953c": ("20070430_123004", "10953"),
    "10953d": ("20070502_040005", "10953"), "10953e": ("20070503_101507", "10953"), "10953f": ("20070505_002405", "10953"),
    "10956a": ("20070516_204206", "10956"), "10956b": ("20070517_161737", "10956"), "10956c": ("20070518_084352", "10956"),
    "10960a": ("20070605_065225", "10960"), "10960b": ("20070607_031637", "10960"), "10960c": ("20070609_142005", "10960"),
    "10961a": ("20070628_065005", "10961"), "10961b": ("20070630_160417", "10961"), "10961c": ("20070702_121704", "10961"),
    "10963a": ("20070711_130117", "10963"), "10963b": ("20070713_123356", "10963"), "10963c": ("20070715_134854", "10963"),
    # these regions have hours in the test too: they never train the net that is tested on that region
    "10978a": ("20071209_111104", "10978"), "10978b": ("20071211_111431", "10978"), "10978c": ("20071213_121805", "10978"),
    "10940a": ("20070201_121405", "jan27_feb01"), "10940b": ("20070203_071906", "jan27_feb01"), "10940c": ("20070205_003205", "jan27_feb01"),
}
# more training regions, images 0.5 to 5 minutes apart (active_hours.py): windows picked as for the test
SPREAD_RASTERS = {
    "n0512a": ("20070512_081715", "2007-05-12"),
    "n0601a": ("20070601_141354", "2007-06-01"),
    "n0506a": ("20070506_050004", "10953"),
    "n0524a": ("20070524_191103", "2007-05-24"),
    "n0325a": ("20070325_230004", "2007-03-25"),
    "n0425a": ("20070425_001405", "2007-04-25"),
    "n0712a": ("20070712_002705", "10963"),
    "n0718a": ("20070718_005810", "10963"),
    "n0802a": ("20070802_190005", "2007-08-02"),
    "n0828a": ("20070828_170405", "2007-08-28"),
    "n1004a": ("20071004_033103", "2007-10-04"),
    "n1113a": ("20071113_052807", "2007-11-13"),
    "n1113b": ("20071113_001702", "2007-11-13b"),
    "n1126a": ("20071126_113241", "2007-11-26"),
    "n1222a": ("20071222_040105", "2007-12-22"),
    "n1203a": ("20071203_160048", "10977"),
    "n1203b": ("20071203_120004", "10977"),
    "n0114a": ("20080114_115604", "2008-01-14"),
    "n0519a": ("20080519_170004", "2008-05-19"),
    "n0603a": ("20090603_075406", "11019"),
    "n0122a": ("20080122_112054", "2008-01-22"),
    "n0923a": ("20090923_103115", "2009-09-23"),
}
# training regions with Hinode's blue continuum (4504 A) next to the G band and Ca II H, for blue.py
BLUE_RASTERS = {
    "b0107b": ("20070107_184504", "jan06_09"), "b0107c": ("20070107_120005", "jan06_09"), "b0108a": ("20070108_181036", "jan06_09"),
    "b1113a": ("20061113_213005", "10923"), "b1114a": ("20061114_163005", "10923"), "b1118a": ("20061118_041347", "10923"),
    "b1118b": ("20061118_222005", "10923"),
    "b0505a": ("20070505_061205", "10953"), "b0505b": ("20070505_091204", "10953"),
    "b0512a": ("20070512_145211", "2007-05-12"), "b0512b": ("20070512_162948", "2007-05-12"),
    "b0524a": ("20070524_122921", "2007-05-24"),
    "b0609a": ("20070609_120947", "10960"),
    "b0912a": ("20070912_121405", "2007-09-12"),
    "b0328a": ("20070328_064604", "2007-03-28"), "b0523a": ("20070523_003635", "2007-05-24"), "b1018a": ("20071018_191105", "2007-10-18"),
    "b1116a": ("20061116_070032", "10923"), "b0423a": ("20070423_111406", "2007-04-23q"),
    # a G frame only every 7 minutes, the blue one a few seconds after it
    "b1201a": ("20061201_032125", "nov30_06"), "b1211a": ("20061211_170008", "10930"),
    "b0105a": ("20070105_005705", "jan06_09"), "b0107a": ("20070107_002106", "jan06_09"),
    "b0118a": ("20070118_085005", "2007-01-18"), "b0122b": ("20070122_013204", "2007-01-18"), "b0122a": ("20070122_080103", "2007-01-22"),
    "b0131a": ("20070131_121010", "jan27_feb01"), "b0201b": ("20070201_074205", "jan27_feb01"), "b0203a": ("20070203_005205", "jan27_feb01"),
    "b0205b": ("20070205_185206", "jan27_feb01"), "b0206a": ("20070206_113310", "2007-02-06n"),
    "b0301a": ("20070301_130106", "10944"), "b0322a": ("20070322_220038", "2007-03-22"), "b0329a": ("20070329_014813", "2007-03-28"),
    "b0427a": ("20070427_000705", "2007-04-28n"),
}
# the test against SP maps (active_hours.py), never for training
TEST_RASTERS = {
    "tq0104a": ("20070104_184008", "jan06_09"),
    "tnov30b": ("20061203_080005", "nov30_06"),
    "t10981a": ("20080106_105505", "10981"),
    "t10988a": ("20080327_112004", "10988"),
    "t11029a": ("20091026_104250", "11029"),
    "t10923a": ("20061113_140005", "10923"),
    "t10923b": ("20061118_171545", "10923"),
    "tq0903b": ("20070905_150405", "2007-09-05c"),
    "tq0925a": ("20070926_153029", "2007-09-26"),
    "t10933b": ("20070108_073004", "jan06_09"),
    "t10981b": ("20080107_071004", "10981"),
    "tq0903a": ("20070905_023104", "2007-09-05w"),
    "tq0105a": ("20070105_072005", "jan06_09"),
    "t11045a": ("20100208_100405", "11045"),
    "t11040a": ("20100112_170137", "11040"),
    "t10923c": ("20061114_071504", "10923"),
}
# Looked at and left out: 28 Apr 2007 (two maps), 22 and 23 Apr 2007 and 17 Dec 2006 have a G frame only every 3 to
# 7 minutes (the net gets three frames a minute apart); 2 Dec 2006 has its G frames outside the SP map.

# filter magnetograms left out of the test because V is minutes away from the G frame; good enough to train on
SLOW_V = {"r10_mar04": 300.0, "r10_jan09": 300.0}  # role: largest gap allowed, s

_base = MH.registry


def registry():
    """The bright-point hours plus these."""
    d = _base()
    if REG.exists():
        d.update({r: c for r, c in json.loads(REG.read_text()).items() if not c.get("skip")})
    return d


def install():
    """Call before importing real_backgrounds, magnetograms or experts: they read the registry when imported."""
    MH.registry = registry


def group(role):
    if role in HOURS:
        return HOURS[role][1]
    return json.loads(REG.read_text()).get(role, {}).get("group") if REG.exists() else None


def patient(MH):
    """DARTS answers "Too Many Requests" now and then: wait and ask again, one request at a time."""
    import io
    import subprocess
    import time

    def get(url, *opt):
        for k in range(8):
            b = subprocess.run(["curl", "-s", "-m", "600", *opt, url], capture_output=True).stdout
            if b and not b.lstrip().startswith(b"Too Many"):
                return b
            time.sleep(5 * (k + 1))
        raise RuntimeError(f"no answer from {url}")

    def hdr(url):
        from astropy.io import fits
        b = get(url, "-r", "0-28799").decode("latin1")
        return fits.Header.fromstring(b.split("END" + " " * 77)[0] + "END" + " " * 77)

    def whole(url):
        from astropy.io import fits
        return fits.open(io.BytesIO(get(url)))
    MH._ls, MH._hdr, MH._get = (lambda u: get(u + "/").decode()), hdr, whole
    return get


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["fetch", "register"])
    p.add_argument("--only", nargs="*")
    p.add_argument("--n", type=int, default=30, help="G frames a minute apart: a slow raster needs half an hour to cross the window")
    a = p.parse_args()
    roles = a.only or list(HOURS)
    if a.cmd == "fetch":
        import sp_hours
        have = json.loads(REG.read_text()) if REG.exists() else {}
        MH.REG = REG
        tempfile.tempdir = tempfile.mkdtemp()  # sp_hours uses a fixed name in the temp folder: two fetches must not share it
        get = patient(MH)
        plain = sp_hours.sp_map
        for r in roles:
            if r in have:
                continue
            s = HOURS[r][0]
            url = f"{sp_hours.L2}/{s[:4]}/{s[4:6]}/{s[6:8]}/SP3D/{s}/{s}.fits"
            local = Path(tempfile.mkdtemp()) / f"{s}.fits"

            def keep_time(path, r=r):  # also save when the slit was at each column
                out = plain(path)
                (MH.DATA / r).mkdir(parents=True, exist_ok=True)
                np.save(MH.DATA / r / "slit_time.npy", out[6] * (out[5] - out[4]).total_seconds())
                return out
            sp_hours.sp_map = keep_time
            try:
                local.write_bytes(get(url))
                sp_hours.main(["fetch", "--url", f"file://{local}", "--role", r, "--n", str(a.n)])
                d = json.loads(REG.read_text())
                d[r]["sp_map"] = url
                REG.write_text(json.dumps(d, indent=1))
            except (Exception, SystemExit) as e:
                print(f"{r}: FAILED, {e}", flush=True)
            finally:
                local.unlink(missing_ok=True)
    else:
        install()
        import magnetograms
        magnetograms.main(["register", "--only", *roles])


if __name__ == "__main__":
    main()
