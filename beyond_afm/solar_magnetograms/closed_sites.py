"""Archives whose robots.txt asks programs to stay out of what these scripts fetch (read 24 December 2026, see DATA_POLICIES.md).

From 24 December 2026, 16:42 UT, to 22:25 UT every script stopped here. Then the owner of this project decided that fetching chosen files is fine, as
nobody archives a site here, if it stays polite: a few files at a time, only what is needed, no second try after a refusal. So check() lets these
addresses pass and says once per site what the site asks. Folders that answer 403 stay closed, and hidden links on list pages are never followed.
"""
import sys

ASKED = {
    "cesar.kso.ac.at": ("/",),  # its .php pages are open
    "nispdata.nso.edu": ("/",),
    "bass2000.obspm.fr": ("/piwigo", "/bass2000/data/", "/cgi-bin/", "?"),
    "sdac.virtualsolar.org": ("/cgi/", "/cgi-bin/"),
    "jsoc.stanford.edu": ("/cgi-bin/", "/SUM", "/data/"),
}
said = set()


def check(url):
    host, _, path = url.split("://")[-1].partition("/")
    path = "/" + path
    if host in said or host == "cesar.kso.ac.at" and path.split("?")[0].endswith(".php"):
        return
    if any(path.startswith(p) or (p == "?" and "?" in path) for p in ASKED.get(host, ())):
        said.add(host)
        print(f"{host} asks programs to stay out of {path.split('?')[0]}: few files, a few at a time, see DATA_POLICIES.md", file=sys.stderr, flush=True)
