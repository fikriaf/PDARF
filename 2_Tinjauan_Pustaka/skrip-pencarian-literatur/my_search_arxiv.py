import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET


def search_arxiv(query, max_results=3):
    url = f"http://export.arxiv.org/api/query?search_query={urllib.parse.quote(query)}&start=0&max_results={max_results}&sortBy=submittedDate&sortOrder=desc"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as response:
            data = response.read()
            root = ET.fromstring(data)

            for i, entry in enumerate(
                root.findall("{http://www.w3.org/2005/Atom}entry")
            ):
                title = (
                    entry.find("{http://www.w3.org/2005/Atom}title")
                    .text.strip()
                    .replace("\n", " ")
                )
                summary = (
                    entry.find("{http://www.w3.org/2005/Atom}summary")
                    .text.strip()
                    .replace("\n", " ")
                )
                published = entry.find("{http://www.w3.org/2005/Atom}published").text
                link = entry.find("{http://www.w3.org/2005/Atom}id").text

                print(f"Title: {title}")
                print(f"Year: {published[:4]}")
                print(f"URL: {link}")
                print(f"Abstract: {summary[:400]}...\n")
    except Exception as e:
        print(f"Error: {e}")


search_arxiv('all:"distribution shift" AND all:"chest x-ray"', 5)
search_arxiv('all:"domain adaptation" AND all:"chest"', 5)
