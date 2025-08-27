import requests

def downloader(url):
    response = requests.get(url)
    with open("document.pdf", "wb") as f:
        f.write(response.content)
    return "document.pdf"


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage python document_download.py <url>")
    else:
        url = sys.argv[1]
        downloader(url) 