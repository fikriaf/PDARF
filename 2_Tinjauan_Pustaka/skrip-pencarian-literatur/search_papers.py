import urllib.request
import json
import urllib.parse

def search_semantic_scholar(query, limit=5):
    base_url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": limit,
        "year": "2021-2026",
        "fields": "title,abstract,url,year,authors"
    }
    url = f"{base_url}?{urllib.parse.urlencode(params)}"
    
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())
            for i, paper in enumerate(data.get('data', [])):
                print(f"[{i+1}] Title: {paper.get('title')}")
                print(f"Year: {paper.get('year')}")
                print(f"URL: {paper.get('url')}")
                abstract = paper.get('abstract') or 'No abstract available'
                print(f"Abstract: {abstract[:500]}...\n")
    except Exception as e:
        print(f"Error: {e}")

print("SEARCH 1: Post-COVID Distribution Shift")
search_semantic_scholar("distribution shift chest x-ray covid", limit=3)

print("SEARCH 2: Chest X-ray Model Calibration Explainable AI")
search_semantic_scholar("chest x-ray model calibration explainable AI", limit=2)

print("SEARCH 3: Post-COVID lung deep learning")
search_semantic_scholar("post-covid pneumonia deep learning chest x-ray", limit=3)
