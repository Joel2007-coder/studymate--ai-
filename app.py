import os, sqlite3, io, re
from datetime import datetime, timezone
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import rag

ALLOWED={'pdf','docx','txt'}
def extract_file(file):
    name=secure_filename(file.filename or 'upload')
    ext=name.rsplit('.',1)[-1].lower() if '.' in name else ''
    raw=file.read()
    if ext=='txt': return raw.decode('utf-8-sig',errors='replace')
    if ext=='pdf':
        from pypdf import PdfReader
        reader=PdfReader(io.BytesIO(raw))
        return '\n'.join(p.extract_text() or '' for p in reader.pages)
    if ext=='docx':
        from docx import Document
        doc=Document(io.BytesIO(raw))
        return '\n'.join(p.text for p in doc.paragraphs)
    raise ValueError('Supported formats: PDF, DOCX and TXT')

def create_app(db='studymate.db'):
    app=Flask(__name__,static_folder='static'); app.config['MAX_CONTENT_LENGTH']=15*1024*1024
    def connect():
        con=sqlite3.connect(db); con.row_factory=sqlite3.Row; return con
    def init():
        with connect() as c:
            c.executescript('''CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY,title TEXT,body TEXT,created_at TEXT);
            CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY,title TEXT,kind TEXT,created_at TEXT);
            CREATE TABLE IF NOT EXISTS chats(id INTEGER PRIMARY KEY,question TEXT,answer TEXT,task TEXT,created_at TEXT);''')
    init()
    def add_material(title,text,kind='notes'):
        parts=rag.chunk(text)
        if not parts: return 0
        now=datetime.now(timezone.utc).isoformat()
        with connect() as c:
            c.execute('INSERT INTO documents(title,kind,created_at) VALUES(?,?,?)',(title,kind,now))
            c.executemany('INSERT INTO chunks(title,body,created_at) VALUES(?,?,?)',[(title,p,now) for p in parts])
        return len(parts)
    def all_chunks():
        with connect() as c: return [dict(r) for r in c.execute('SELECT id,title,body FROM chunks ORDER BY id')]
    @app.get('/')
    def home(): return send_from_directory(app.static_folder,'index.html')
    @app.get('/api/health')
    def health(): return jsonify(status='ok',app='StudyMate AI',gemini_configured=bool(os.getenv('GEMINI_API_KEY')))
    @app.post('/api/notes')
    def add_notes():
        d=request.get_json(silent=True) or {}; text=str(d.get('text','')).strip()
        if not text: return jsonify(error='Notes are empty'),400
        return jsonify(chunks=add_material(str(d.get('title') or 'Untitled')[:160],text))
    @app.post('/api/upload')
    def upload():
        f=request.files.get('file')
        if not f or not f.filename: return jsonify(error='Choose a file first'),400
        ext=f.filename.rsplit('.',1)[-1].lower() if '.' in f.filename else ''
        if ext not in ALLOWED: return jsonify(error='Supported formats: PDF, DOCX and TXT'),400
        try: text=extract_file(f)
        except Exception as e: return jsonify(error=f'Could not read file: {str(e)[:180]}'),400
        if not text.strip(): return jsonify(error='No readable text found. Scanned PDFs need OCR and are not supported yet.'),400
        n=add_material(f.filename,text,'upload')
        return jsonify(message='Document indexed successfully',title=f.filename,chunks=n,characters=len(text))
    @app.get('/api/notes')
    def list_notes():
        with connect() as c:
            docs=[dict(r) for r in c.execute('SELECT id,title,kind,created_at FROM documents ORDER BY id DESC')]
            count=c.execute('SELECT COUNT(*) n FROM chunks').fetchone()['n']
        return jsonify(documents=docs,chunks=count)
    @app.delete('/api/notes')
    def clear():
        with connect() as c: c.execute('DELETE FROM chunks'); c.execute('DELETE FROM documents')
        return jsonify(ok=True)
    @app.post('/api/generate')
    def generate():
        d=request.get_json(silent=True) or {}; task=d.get('task','ask'); q=str(d.get('query','')).strip()
        if task not in rag.TASKS: return jsonify(error='Unknown learning task'),400
        if task in ('ask','explain') and not q: return jsonify(error='Enter a question'),400
        materials=all_chunks()
        if not materials: return jsonify(error='Add notes or upload a document first'),400
        try: result=rag.answer(task,q,[x['body'] for x in materials],str(d.get('difficulty','beginner')),str(d.get('subject','')))
        except ValueError as e: return jsonify(error=str(e)),400
        if task in ('ask','explain'):
            with connect() as c: c.execute('INSERT INTO chats(question,answer,task,created_at) VALUES(?,?,?,?)',(q,result['answer'],task,datetime.now(timezone.utc).isoformat()))
        return jsonify(result)
    @app.post('/api/evaluate')
    def evaluate():
        d=request.get_json(silent=True) or {}; q=str(d.get('question','')).strip(); a=str(d.get('answer','')).strip(); marks=int(d.get('marks',5))
        if not q or not a: return jsonify(error='Enter both the question and your answer'),400
        if marks not in (2,5,10): return jsonify(error='Marks must be 2, 5 or 10'),400
        materials=all_chunks()
        if not materials: return jsonify(error='Add study material first'),400
        prompt=rag.build_prompt('exam'+str(marks),q,rag.retrieve(q,[x['body'] for x in materials],7))
        prompt += f'\n\nSTUDENT ANSWER TO EVALUATE:\n{a}\nEvaluate the student answer against the context. Return: estimated score out of {marks}, what is correct, missing points, corrections, and an improved model answer. Be fair and do not award unsupported claims.'
        try: result={'feedback':rag.call_llm(prompt),'mode':'gemini'}
        except Exception as e: return jsonify(error='Answer evaluation needs a working GEMINI_API_KEY: '+str(e)[:120]),503
        return jsonify(result)
    @app.get('/api/history')
    def history():
        with connect() as c: rows=[dict(r) for r in c.execute('SELECT id,question,answer,task,created_at FROM chats ORDER BY id DESC LIMIT 30')]
        return jsonify(history=rows)
    @app.delete('/api/history')
    def clear_history():
        with connect() as c: c.execute('DELETE FROM chats')
        return jsonify(ok=True)
    @app.errorhandler(413)
    def too_large(_): return jsonify(error='File too large. Maximum upload size is 15 MB.'),413
    return app

# Vercel deployment configuration
db_path = "/tmp/studymate.db" if os.getenv("VERCEL") else "studymate.db"

app = create_app(db=db_path)

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=False
    )