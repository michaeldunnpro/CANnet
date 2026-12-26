# Data policies of the solar archives used here

Read on 24 December 2026 unless noted. "Programs" is what the site's `robots.txt` says to automated clients.

| Archive | Use | Credit asked for | Programs |
|---|---|---|---|
| Kanzelhöhe, `cesar.kso.ac.at` (H-alpha, 1973 to today; calcium K since July 2010; white light) | non-profit; send a copy of papers before publishing (read earlier) | "H-alpha data were provided by the Kanzelhöhe Observatory, University of Graz, Austria" | asked to stay out, except `.php` pages |
| NSO / Kitt Peak, `nispdata.nso.edu` (magnetograms 1974 to 2003, Sacramento Peak H-alpha) | "freely available with one restriction": the credit | "NSO/Kitt Peak data used here are produced cooperatively by NSF/NOAO, NASA/GSFC, and NOAA/SEL" | asked to stay out altogether |
| Meudon, `bass2000.obspm.fr` (H-alpha since 1909) | CC BY-NC-SA 4.0: science and education, not commercial, results built on it shared under the same licence; ask the providers before publishing | "We acknowledge Paris Observatory for the use of spectroheliograms", provided by BASS2000 | asked to stay out of `/piwigo*` (all images before 1980), `/bass2000/data/`, `/cgi-bin/` and every address with a `?` |
| NOAA's archive, `www.ngdc.noaa.gov/stp/space-weather/solar-data/` (McMath-Hulbert Observatory: H-alpha 1948 to 1966 and calcium K 1948 to 1979 as scans of prints; its daily list of plages 1942 to 1979; read 26 December 2026) | legacy data "as is"; the catalogue entry on [data.gov](https://catalog.data.gov/dataset/calcium-chromosphere-observed-from-mcmath-hulbert-observatory) names CC0; no terms on the pages themselves, questions to ncei.info@noaa.gov | none asked for; we name the McMath-Hulbert Observatory, University of Michigan, and NOAA's National Centers for Environmental Information | these folders are not closed; a pause of 60 seconds is asked of crawlers. We fetched 7,190 chosen pictures, two at a time |
| Mitaka (Tokyo), `solarwww.mtk.nao.ac.jp` (H-alpha 1957 to today, calcium K and white light since 1917, magnetic maps since 2010) | free to use with credit, also for research; tell them before publishing an article | "Credit: NAOJ" | no `robots.txt` found |
| Mount Wilson sunspot drawings 1917 on, `archive.org` (collection `mountwilsonobservatory`) | open to the public and to science; send papers to the UCLA group before publishing | that the study uses data from the synoptic program at the 150-Foot Solar Tower, operated by UCLA with funding from NASA, ONR and NSF, under agreement with the Mt. Wilson Institute | open, except `/control/` and `/report/` |
| Stanford's JSOC, `jsoc.stanford.edu` (magnetograms of SOHO and SDO) | not read | not read | `/cgi-bin/`, `/SUM*` and `/data/` listed as closed, which are the search and the files used here; the same site offers that search for scripts, so this may be meant for search engines |
| Virtual Solar Observatory, `sdac.virtualsolar.org` (lists of images) | not read | not read | `/cgi/vsoi` listed as closed, which is the search that programs are given; perhaps meant for search engines too |
| OMNI, the field and wind near Earth since November 1963, public copy `s3://gov-nasa-hdrl-data1` (NASA's HelioCloud; read 25 December) | open | NASA/GSFC's Space Physics Data Facility, OMNIWeb service | a public bucket meant for programs |
| Greenland's magnetometers (Thule, Godhavn), same bucket, `spdf/cdaweb/data/themis/thg/greenland_gmag/` (read 25 December) | "freely available for scientific users"; for commercial use ask DTU Space | DTU Space; THEMIS and CDAWeb for the files | same bucket |
| Mount Wilson sunspot polarities 1917 to 2016, `historicalsolardata.org` | CC BY 4.0 according to the page of the ISSI team | not read | server down (error 521) |

Downloads made before this was read: the H-alpha images of `full_disk*.py`, the magnetograms of `full_disk_old_film.py`, and the SOHO and SDO magnetograms and image lists were
fetched by program, although the `robots.txt` of these sites asks programs to stay out of those folders. Nothing has been downloaded from Meudon's gallery.

**How this project handles it, decided by its owner on 24 December 2026:** fetching chosen files for a study is fine, as nobody archives a site here, but politely: a few files at a
time, only what is needed, no second try after a refusal, folders that answer 403 stay closed, hidden links on list pages are never followed. `closed_sites.py` says once per run what a
site asks. For a few hours on that day the scripts stopped before these sites instead; the first 164 Kitt Peak files of `kitt_peak_downloads.md` were fetched in that time by the owner, with
`get_kitt_peak.py`. On 25 December 2,005 daily film images of Kanzelhöhe (1974 to 1992) and 67 more Kitt Peak files were fetched, two at a time with a pause after each; later that day
840 more images of Kanzelhöhe and 1,684 more Kitt Peak files, in the same way, then 962 images of 2010 to 2026 and 593 of SDO/HMI's
magnetograms (`jsoc1.stanford.edu`, no robots.txt found there), fetched again after they had been lost with a restart. In the afternoon 225 more of SDO/HMI's magnetograms, and
for the 966 days that have an H-alpha image Kanzelhöhe's calcium K image (`caiis/FITS/synoptic/`, 904 files) and white-light picture (`phokads/JPEG/synoptic/`, 961 files, linked from the open page
`synoptic/con_days.php`; the folder of the white-light FITS files answers 403 and was left alone). Mitaka's archive is switched off from 25 December 2026 to 4 January 2027.

**Kodaikanal Solar Observatory** (kso.iiap.res.in, read 26 December 2026): "available for public use"; publications are asked to cite the observatory's papers and to carry this acknowledgement: "Kodaikanal solar observatory is a facility of Indian Institute of Astrophysics, Bangalore, India. This data is now available for public use at http://kso.iiap.res.in through a service developed at IUCAA under the Data Driven Initiatives project funded by the National Knowledge Network." No licence for passing the files on is named, so the plates stay out of the repository. At most 1,000 images a request.
