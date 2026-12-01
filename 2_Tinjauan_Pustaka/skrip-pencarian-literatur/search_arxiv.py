import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET

def search_arxiv(query, max_results=3):
    url = f"http://export.arxiv.org/api/query?search_query={urllib.parse.quote(query)}&start=0&max_results={max_results}&sortBy=submittedDate&sortOrder=desc"
    try:
        with urllib.request.urlopen(url) as response:
            data = response.read()
            root = ET.fromstring(data)
            
            for i, entry in enumerate(root.findall('{http://www.w3.org/2005/Atom}entry')):
                title = entry.find('{http://www.w3.org/2005/Atom}title').text.strip().replace('\n', ' ')
                summary = entry.find('{http://www.w3.org/2005/Atom}summary').text.strip().replace('\n', ' ')
                published = entry.find('{http://www.w3.org/2005/Atom}published').text
                link = entry.find('{http://www.w3.org/2005/Atom}id').text
                
                print(f"[{i+1}] Title: {title}")
                print(f"Year: {published[:4]}")
                print(f"URL: {link}")
                print(f"Abstract: {summary[:400]}...\n")
    except Exception as e:
        print(f"Error: {e}")

print("--- ArXiv Search 1: distribution shift medical imaging chest x-ray ---")
search_arxiv("all:\"distribution shift\" AND all:\"chest x-ray\"", 3)

print("--- ArXiv Search 2: post-covid deep learning ---")
search_arxiv("all:\"post-covid\" AND all:\"deep learning\"", 3)

print("--- ArXiv Search 3: domain adaptation chest x-ray explainable ---")
search_arxiv("all:\"domain adaptation\" AND all:\"chest x-ray\"", 3)

