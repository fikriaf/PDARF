import urllib.request
import xml.etree.ElementTree as ET
import urllib.parse
import sys


def fetch_abstract(pmid):
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={pmid}&retmode=xml"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req) as response:
            data = response.read()
            root = ET.fromstring(data)
            article = root.find(".//Article")
            if article is None:
                print("Article not found in XML")
                return ""
            title = article.find("ArticleTitle").text
            abstract_elem = article.find(".//Abstract")

            abstract_text = ""
            if abstract_elem is not None:
                for abst_text in abstract_elem.findall("AbstractText"):
                    if abst_text.text:
                        abstract_text += abst_text.text + " "
            else:
                abstract_text = "No abstract"

            print(f"Title: {title}")
            print(f"Abstract: {abstract_text}\n")
            return f"Title: {title}\nAbstract: {abstract_text}"
    except Exception as e:
        print(f"Error fetching {pmid}: {e}")


if __name__ == "__main__":
    fetch_abstract(sys.argv[1])
