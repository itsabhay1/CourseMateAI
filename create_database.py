# load the document or website
# split into chunks
# create the embeddings
# store into chroma (no persistent directory)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4
from sources import read_file, read_url


def create_database(uploaded_file, urls, embedding_model):
    docs = []

    if uploaded_file is not None:
        if uploaded_file.name.lower().endswith('.pdf'):
            # PyPDFLoader needs a file path. The temporary file is deleted after loading.
            with TemporaryDirectory() as directory:
                path = Path(directory) / 'uploaded.pdf'
                path.write_bytes(uploaded_file.getvalue())
                data = PyPDFLoader(str(path))
                docs = data.load()
                for doc in docs:
                    doc.metadata['source'] = uploaded_file.name
        else:
            docs = read_file(uploaded_file.name, uploaded_file.getvalue())

    for url in urls:
        docs.extend(read_url(url))

    docs = [doc for doc in docs if doc.page_content.strip()]
    if not docs:
        raise ValueError('No readable text found. Scanned PDFs require OCR.')
    if sum(len(doc.page_content) for doc in docs) > 600_000:
        raise ValueError('The extracted text is too large. Use a smaller source.')

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200
    )

    chunks = splitter.split_documents(docs)

    vectorStore = Chroma.from_documents(
        documents = chunks,
        embedding = embedding_model,
        collection_name = f'coursemate_{uuid4().hex}'
    )

    return vectorStore
