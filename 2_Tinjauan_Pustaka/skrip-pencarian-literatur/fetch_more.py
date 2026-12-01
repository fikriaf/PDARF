import urllib.request
import xml.etree.ElementTree as ET
import sys

def fetch_abstract(pmid):
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={pmid}&retmode=xml"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req) as response:
            data = response.read()
            root = ET.fromstring(data)
            article = root.find('.//Article')
            title = article.find('ArticleTitle').text
            abstract_elem = article.find('.//Abstract')
            
            abstract_text = ""
            if abstract_elem is not None:
                for abst_text in abstract_elem.findall('AbstractText'):
                    if abst_text.text:
                        abstract_text += abst_text.text + " "
            else:
                abstract_text = "No abstract"
                
            # Safely print to handle charmap issues
            sys.stdout.buffer.write(f"PMID: {pmid}\n".encode('utf-8'))
            sys.stdout.buffer.write(f"Title: {title}\n".encode('utf-8'))
            sys.stdout.buffer.write(f"Abstract: {abstract_text}\n\n".encode('utf-8'))
    except Exception as e:
        print(f"Error fetching {pmid}: {e}")

fetch_abstract('41758880')
