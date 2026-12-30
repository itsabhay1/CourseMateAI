"""Read one uploaded file and public URLs as LangChain documents."""
from __future__ import annotations

import csv
import http.client
import io
import ipaddress
import json
import socket
import ssl
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

from bs4 import BeautifulSoup
from docx import Document as WordDocument
from langchain_core.documents import Document
from pypdf import PdfReader

FILE_TYPES = ['pdf', 'txt', 'md', 'docx', 'csv', 'json', 'html', 'htm']
MAX_UPLOAD = 15 * 1024 * 1024
MAX_DOWNLOAD = 5 * 1024 * 1024


def read_file(name, data, source=None):
    """Extract text, keeping the original filename and PDF page numbers."""
    source = source or name
    ext = Path(name).suffix.lower()
    if not data or len(data) > MAX_UPLOAD:
        raise ValueError('File must be non-empty and at most 15 MB.')

    def doc(text, location='Document'):
        return Document(page_content=text.strip(), metadata={'source': source, 'location': location})

    if ext == '.pdf':
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError('Password-protected PDFs are not supported.')
        if len(reader.pages) > 500:
            raise ValueError('Please split PDFs longer than 500 pages.')
        documents = [doc(page.extract_text() or '', f'Page {i}') for i, page in enumerate(reader.pages, 1)]
    elif ext == '.docx':
        import zipfile
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(item.file_size for item in archive.infolist()) > 100 * 1024 * 1024:
                raise ValueError('Expanded Word document is too large.')
        word = WordDocument(io.BytesIO(data))
        lines = [p.text for p in word.paragraphs]
        for table in word.tables:
            lines.extend(' | '.join(cell.text for cell in row.cells) for row in table.rows)
        documents = [doc('\n'.join(lines))]
    elif ext in ('.html', '.htm'):
        soup = BeautifulSoup(data, 'html.parser')
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'noscript', 'aside', 'form']):
            tag.decompose()
        body = soup.find('article') or soup.find('main') or soup.body or soup
        documents = [doc(body.get_text('\n', strip=True), 'Web page')]
    elif ext in ('.txt', '.md', '.csv', '.json'):
        text = data.decode('utf-16') if data.startswith((b'\xff\xfe', b'\xfe\xff')) else data.decode('utf-8-sig', errors='replace')
        if ext == '.csv':
            text = '\n'.join(' | '.join(row) for row in csv.reader(io.StringIO(text)))
        elif ext == '.json':
            text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
        documents = [doc(text)]
    else:
        raise ValueError('Unsupported file type.')
    documents = [d for d in documents if d.page_content]
    if not documents:
        raise ValueError('No readable text found. Scanned PDFs require OCR first.')
    return documents


# A public-only fetcher: every redirect is checked; HTTP connects to the
# verified IP directly, preventing redirects or DNS rebinding to private hosts.
class PublicHTTPS(http.client.HTTPSConnection):
    def __init__(self, host, ip):
        super().__init__(host, 443, timeout=12, context=ssl.create_default_context())
        self.ip = ip

    def connect(self):
        sock = socket.create_connection((self.ip, self.port), self.timeout)
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise


class PublicHTTP(http.client.HTTPConnection):
    def __init__(self, host, ip):
        super().__init__(host, 80, timeout=12)
        self.ip = ip

    def connect(self):
        self.sock = socket.create_connection((self.ip, self.port), self.timeout)


def read_url(url):
    """Import text from a public static webpage or a PDF URL."""
    for _ in range(5):
        parsed = urlsplit(url)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError('Enter a public HTTP or HTTPS URL.')
        port = 443 if parsed.scheme == 'https' else 80
        if parsed.port not in (None, port):
            raise ValueError('Only standard HTTP(S) ports are supported.')
        host = parsed.hostname.encode('idna').decode('ascii')
        ips = {item[4][0] for item in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
        if not ips or any(not ipaddress.ip_address(ip).is_global for ip in ips):
            raise ValueError('Private network addresses cannot be imported.')
        ip = sorted(ips, key=lambda address: ':' in address)[0]
        conn = PublicHTTPS(host, ip) if parsed.scheme == 'https' else PublicHTTP(host, ip)
        path = urlunsplit(('', '', parsed.path or '/', parsed.query, ''))
        try:
            conn.request('GET', path, headers={'User-Agent': 'CourseMateAI/1.0', 'Accept-Encoding': 'identity'})
            response = conn.getresponse()
            if response.status in (301, 302, 303, 307, 308):
                location = response.getheader('Location')
                if not location:
                    raise ValueError('Invalid website redirect.')
                url = urljoin(url, location)
                continue
            if response.status != 200:
                raise ValueError(f'Website returned HTTP {response.status}.')
            content_type = (response.getheader('Content-Type') or '').split(';')[0].lower()
            if response.getheader('Content-Encoding', 'identity').lower() not in ('', 'identity'):
                raise ValueError('This website returned an unsupported compressed response.')
            data = response.read(MAX_DOWNLOAD + 1)
            if len(data) > MAX_DOWNLOAD:
                raise ValueError('Web downloads must be at most 5 MB.')
        finally:
            conn.close()
        if content_type == 'application/pdf' or data.startswith(b'%PDF-'):
            name = 'web.pdf'
        elif content_type in ('text/html', 'application/xhtml+xml') or data.lstrip().lower().startswith((b'<!doctype html', b'<html')):
            name = 'web.html'
        elif content_type == 'application/json':
            name = 'web.json'
        elif content_type == 'text/csv':
            name = 'web.csv'
        elif content_type.startswith('text/'):
            name = 'web.txt'
        else:
            raise ValueError('This URL does not contain a supported webpage or document.')
        return read_file(name, data, source=url)
    raise ValueError('Too many website redirects.')
