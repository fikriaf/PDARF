import urllib.request
import json
import urllib.parse
import time

def search_pubmed(query, max_results=3):
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    
    # Step 1: Search
    search_url = f"{base_url}esearch.fcgi?db=pubmed&term={urllib.parse.quote(query)}&retmode=json&retmax={max_results}"
    try:
        req = urllib.request.Request(search_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())
            id_list = data.get('esearchresult', {}).get('idlist', [])
            
        if not id_list:
            print("No results found.")
            return

        # Step 2: Fetch details
        ids = ",".join(id_list)
        fetch_url = f"{base_url}esummary.fcgi?db=pubmed&id={ids}&retmode=json"
        
        req = urllib.request.Request(fetch_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            details = json.loads(response.read().decode())
            
            for uid in id_list:
                doc = details.get('result', {}).get(uid, {})
                print(f"[{uid}] Title: {doc.get('title')}")
                print(f"Year: {doc.get('pubdate', '')[:4]}")
                print(f"Source: {doc.get('source')}")
                print(f"URL: https://pubmed.ncbi.nlm.nih.gov/{uid}/")
                print("")
    except Exception as e:
        print(f"Error: {e}")

print("--- PubMed Search 1: distribution shift AND chest x-ray ---")
search_pubmed("(\"distribution shift\"[Title/Abstract] OR \"domain adaptation\"[Title/Abstract]) AND (\"chest x-ray\"[Title/Abstract] OR \"radiograph\"[Title/Abstract]) AND (2021:2026[pdat])", 3)
time.sleep(1)

print("--- PubMed Search 2: deep learning AND chest x-ray AND explainable AI ---")
search_pubmed("(\"deep learning\"[Title/Abstract]) AND (\"explainable\"[Title/Abstract] OR \"XAI\"[Title/Abstract]) AND (\"calibration\"[Title/Abstract] OR \"reliability\"[Title/Abstract]) AND (2021:2026[pdat])", 3)
time.sleep(1)

print("--- PubMed Search 3: post-covid pneumonia deep learning ---")
search_pubmed("(\"post-covid\"[Title/Abstract] OR \"long covid\"[Title/Abstract]) AND (\"deep learning\"[Title/Abstract] OR \"machine learning\"[Title/Abstract]) AND (2021:2026[pdat])", 3)
