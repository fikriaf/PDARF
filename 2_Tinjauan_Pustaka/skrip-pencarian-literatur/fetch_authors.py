import urllib.request
import json
import sys


def get_citation(pmid):
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    fetch_url = f"{base_url}esummary.fcgi?db=pubmed&id={pmid}&retmode=json"

    req = urllib.request.Request(fetch_url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req) as response:
            details = json.loads(response.read().decode())
            doc = details.get("result", {}).get(pmid, {})

            title = doc.get("title", "")
            authors = [author["name"] for author in doc.get("authors", [])]
            journal = doc.get("source", "")
            pubdate = doc.get("pubdate", "")
            volume = doc.get("volume", "")
            issue = doc.get("issue", "")
            pages = doc.get("pages", "")
            doi = doc.get("elocationid", "")

            author_str = ", ".join(authors) if authors else "Authors"
            if len(authors) > 3:
                author_str = f"{authors[0]}, et al."
            elif authors:
                author_str = ", ".join([a.replace(" ", ", ") for a in authors])

            year = pubdate.split(" ")[0] if pubdate else "2025"

            doi_str = doi.replace("doi: ", "https://doi.org/") if "doi:" in doi else doi

            print(
                f"[{pmid}] {author_str}. ({year}). {title} {journal}, {volume}({issue}), {pages}. {doi_str}"
            )
            return

    except Exception as e:
        print(f"Error: {e}")


get_citation("40700447")
get_citation("41402004")
