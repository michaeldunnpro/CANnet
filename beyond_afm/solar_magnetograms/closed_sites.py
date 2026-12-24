"""Archives whose robots.txt asks programs to stay out of what these scripts used to fetch (read 24 December 2026, see DATA_POLICIES.md).

Every download asks here first and stops with an error. The files can still be fetched by hand in a browser. When an observatory agrees to downloads
by program, take its line out.
"""
CLOSED = {
    "cesar.kso.ac.at": ("/",),  # its .php pages are open
    "nispdata.nso.edu": ("/",),
    "bass2000.obspm.fr": ("/piwigo", "/bass2000/data/", "/cgi-bin/", "?"),
    "sdac.virtualsolar.org": ("/cgi/", "/cgi-bin/"),
    "jsoc.stanford.edu": ("/cgi-bin/", "/SUM", "/data/"),
}


def check(url):
    host, _, path = url.split("://")[-1].partition("/")
    path = "/" + path
    if host == "cesar.kso.ac.at" and path.split("?")[0].endswith(".php"):
        return
    if any(path.startswith(p) or (p == "?" and "?" in path) for p in CLOSED.get(host, ())):
        raise PermissionError(f"{host} asks programs not to fetch {path.split('?')[0]}: download it by hand, see DATA_POLICIES.md")
