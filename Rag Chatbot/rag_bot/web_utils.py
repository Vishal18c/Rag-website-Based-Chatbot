import urllib.request
import urllib.error
from bs4 import BeautifulSoup
from markdownify import markdownify
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

def extract_text_from_url(url: str) -> list[tuple[int, str]]:
    """
    Fetches a URL, scrapes its HTML content using BeautifulSoup, 
    and converts the core readable elements strictly into structured Markdown.
    Treats the website as single 'page 0'.
    """
    if not (url.startswith("http://") or url.startswith("https://")):
        url = "http://" + url

    # Many financial sites (like NSE India) use Akamai/Cloudflare and will timeout or block "Bot" user-agents.
    # Spoofing a standard modern browser with typical Accept headers usually circumvents simple blocks.
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1"
        }
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            html_bytes = response.read()

            content_type = response.headers.get_content_charset()
            if content_type is None:
                content_type = "utf-8"
            
            html_text = html_bytes.decode(content_type, errors="ignore")
    except Exception as e:
        raise RuntimeError(f"Failed to fetch {url}: {e}")

    # Use BeautifulSoup to isolate structure safely.
    soup = BeautifulSoup(html_text, "html.parser")
    
    # Prune junk tags
    for element in soup(["script", "style", "nav", "footer", "aside"]):
        element.decompose()

    # Prefer <main> or <article> if available, else body
    main_content = soup.find("main") or soup.find("article") or soup.find("body") or soup
    
    # Convert safely to Markdown keeping headers, links, and tables intact!
    markdown_text = markdownify(str(main_content), heading_style="ATX", strip=["a", "img"], escape_asterisks=False)
    
    # Clean up massive space blocks
    import re
    markdown_text = re.sub(r'\n{3,}', '\n\n', markdown_text).strip()

    return [(0, markdown_text)]


def split_website_into_documents(pages: list[tuple[int, str]], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """
    RAG "Best Practice" for Websites: Use MarkdownHeaderTextSplitter to group text 
    by their semantic headers prior to chunking by characters.
    """
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
        ("####", "Header 4"),
    ]
    
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    
    # We use a fallback character splitter in case a single header block exceeds chunk limits
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    final_docs = []
    chunk_counter = 0

    for page_index, md_text in pages:
        md_docs = markdown_splitter.split_text(md_text)
        
        # After structural splitting, run through recursive character splitter
        sub_docs = char_splitter.split_documents(md_docs)
        
        for doc in sub_docs:
            doc.metadata["page"] = page_index
            doc.metadata["chunk_index"] = chunk_counter
            final_docs.append(doc)
            chunk_counter += 1

    return final_docs
