import io
import rag
from app import create_app

def test_chunk_edges():
    assert rag.chunk('') == []
    assert len(rag.chunk('word ' * 300)) > 1

def test_retrieval_picks_relevant():
    hits=rag.retrieve('what is a token',['Cats sleep a lot.','A token is a piece of text.'])
    assert hits and 'token' in hits[0][0]

def test_api_flow(tmp_path,monkeypatch):
    monkeypatch.delenv('GEMINI_API_KEY',raising=False)
    c=create_app(str(tmp_path/'t.db')).test_client()
    assert c.post('/api/notes',json={'text':''}).status_code==400
    c.post('/api/notes',json={'text':'RAG retrieves documents before generating an answer.'})
    r=c.post('/api/generate',json={'task':'ask','query':'What does RAG retrieve?'}).get_json()
    assert r['mode']=='offline' and 'documents' in r['answer']
    assert c.get('/api/notes').get_json()['chunks']>0
    assert c.get('/api/history').get_json()['history']

def test_upload_txt(tmp_path):
    c=create_app(str(tmp_path/'u.db')).test_client()
    r=c.post('/api/upload',data={'file':(io.BytesIO(b'Neural networks learn patterns.'),'notes.txt')},content_type='multipart/form-data')
    assert r.status_code==200 and r.get_json()['chunks']>=1

def test_task_validation(tmp_path):
    c=create_app(str(tmp_path/'v.db')).test_client()
    assert c.post('/api/generate',json={'task':'unknown'}).status_code==400
    assert c.post('/api/upload',data={'file':(io.BytesIO(b'x'),'bad.exe')},content_type='multipart/form-data').status_code==400
