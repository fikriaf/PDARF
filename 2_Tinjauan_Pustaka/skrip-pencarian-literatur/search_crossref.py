import requests


def search_crossref(query, rows=5):
    url = f"https://api.crossref.org/works?query={requests.utils.quote(query)}&rows={rows}&sort=published&order=desc"
    headers = {"User-Agent": "MyBot/1.0 (mailto:test@example.com)"}
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        data = response.json()
        for i, item in enumerate(data["message"]["items"]):
            title = item.get("title", [""])[0]
            year = item.get("published-print", {}).get("date-parts", [[None]])[0][0]
            if not year:
                year = item.get("published-online", {}).get("date-parts", [[None]])[0][
                    0
                ]
            doi = item.get("DOI", "")
            print(f"{i + 1}. {title} ({year})")
            print(f"DOI: {doi}")
            print("-" * 20)
    else:
        print(f"Error: {response.status_code}")


search_crossref("distribution shift chest x-ray post-covid deep learning", 5)
