from flask import Flask, render_template, request, url_for, redirect, jsonify, session, flash
import sqlite3
import os
import csv
import uuid
import threading
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

# ------------------------------------------------------------------
# Background job store  { job_id: {"step": str, "done": bool,
#                                  "success": bool, "message": str,
#                                  "paper": dict|None } }
# ------------------------------------------------------------------
_jobs: dict = {}
_jobs_lock = threading.Lock()

from rag_engine import (
    get_rag_answer,           # returns {"answer": str, "papers": list[dict]}
    update_paper_embedding,   # (paper_id, abstract) -> None
    preload_rag_models,       # () -> None  — warms up embedding model at startup
    extract_metadata_from_text,
    clean_extracted_text,
    invalidate_search_cache,
    extract_text_from_pdf_best,
)

app = Flask(__name__)
app.secret_key = "mysecretkey123"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

USER_DB = os.path.join(BASE_DIR, "database.db")
RESEARCH_DB = os.path.join(BASE_DIR, "research_embeddings.db")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "research_pdf")
TXT_FOLDER    = os.path.join(BASE_DIR, "research_txt")
CSV_FOLDER    = os.path.join(BASE_DIR, "research_csv_extract")
CSV_FILE      = os.path.join(CSV_FOLDER, "txt_to_csv.csv")

ALLOWED_EXTENSIONS = {"pdf", "txt", "docx"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TXT_FOLDER,    exist_ok=True)
os.makedirs(CSV_FOLDER,    exist_ok=True)


# ------------------------------------------------------------------
# DB helpers
# ------------------------------------------------------------------
def get_user_connection():
    conn = sqlite3.connect(USER_DB)
    conn.row_factory = sqlite3.Row
    return conn


def get_research_connection():
    conn = sqlite3.connect(RESEARCH_DB)
    conn.row_factory = sqlite3.Row
    # WAL mode so reads don't block writes from rag_engine
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def ensure_papers_columns(conn):
    cur = conn.execute("PRAGMA table_info(papers)")
    columns = [row["name"] for row in cur.fetchall()]
    if "paper_url" not in columns:
        conn.execute("ALTER TABLE papers ADD COLUMN paper_url TEXT DEFAULT ''")
        conn.commit()


def init_db():
    # users table in database.db
    conn = get_user_connection()
    conn.execute("""
       CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user', 'admin'))
        )
    """)
    conn.commit()
    conn.close()

    # papers table in research_embeddings.db
    conn = get_research_connection()
    conn.execute("""
       CREATE TABLE IF NOT EXISTS papers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            authors TEXT NOT NULL,
            year TEXT NOT NULL,
            abstract TEXT NOT NULL,
            conference_id TEXT NOT NULL,
            publisher TEXT DEFAULT '',
            paper_url TEXT DEFAULT '',
            embedding BLOB
        )
    """)
    conn.commit()
    ensure_papers_columns(conn)
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_paper
        ON papers(lower(trim(title)), lower(trim(authors)), trim(year))
    """)
    conn.commit()
    conn.close()


def add_user(username, password, role):
    conn = get_user_connection()
    hashed_password = generate_password_hash(password)
    try:
        conn.execute(
            "INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
            (username, hashed_password, role)
        )
        conn.commit()
    except sqlite3.IntegrityError:
        print(f"User '{username}' already exists.")
    finally:
        conn.close()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_text_from_file(filepath):
    ext = filepath.rsplit(".", 1)[1].lower()

    if ext == "txt":
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return clean_extracted_text(f.read().strip())

    elif ext == "pdf":
        try:
            return extract_text_from_pdf_best(filepath)
        except Exception as e:
            print("PDF extraction error:", e)
            return ""

    elif ext == "docx":
        try:
            from docx import Document
            doc = Document(filepath)
            text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
            return clean_extracted_text(text.strip())
        except Exception as e:
            print("DOCX extraction error:", e)
            return ""

    return ""


def paper_exists(conn, title, authors, year):
    cur = conn.execute("""
        SELECT 1
        FROM papers
        WHERE lower(trim(title)) = lower(trim(?))
          AND lower(trim(authors)) = lower(trim(?))
          AND trim(year) = trim(?)
        LIMIT 1
    """, (title, authors, year))
    return cur.fetchone() is not None


def extract_metadata_with_rag(full_text, filename):
    metadata = extract_metadata_from_text(full_text, filename)
    cleaned = {
        "title": str(metadata.get("title", "")).strip(),
        "authors": str(metadata.get("authors", "")).strip(),
        "year": str(metadata.get("year", "")).strip(),
        "abstract": str(metadata.get("abstract", "")).strip(),
        "conference_id": str(metadata.get("conference_id", "")).strip(),
        "publisher": str(metadata.get("publisher", "")).strip()
    }
    print(f"DEBUG metadata extracted from {filename}: {cleaned}")
    return cleaned


def save_extracted_text(original_filename: str, text: str) -> str:
    """
    Save cleaned extracted text to research_txt/<stem>.txt.
    Returns the path written.
    """
    stem = os.path.splitext(original_filename)[0]
    txt_path = os.path.join(TXT_FOLDER, stem + ".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)
    return txt_path


def append_to_csv(metadata: dict, txt_filename: str) -> None:
    """
    Append one row to research_csv_extract/txt_to_csv.csv.
    Creates the file with a header row if it does not exist yet.
    """
    fieldnames = ["txt_filename", "title", "authors", "year",
                  "abstract", "conference_id", "publisher"]
    file_exists = os.path.isfile(CSV_FILE)
    with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "txt_filename":  txt_filename,
            "title":         metadata.get("title", ""),
            "authors":       metadata.get("authors", ""),
            "year":          metadata.get("year", ""),
            "abstract":      metadata.get("abstract", ""),
            "conference_id": metadata.get("conference_id", ""),
            "publisher":     metadata.get("publisher", ""),
        })


# ------------------------------------------------------------------
# MAIN LANDING PAGE
# ------------------------------------------------------------------
@app.route("/")
def main_page():
    return render_template("Main.html")


# ------------------------------------------------------------------
# WELCOME PAGE
# ------------------------------------------------------------------
@app.route("/welcome")
def welcome():
    return render_template("welcome.html")


# ------------------------------------------------------------------
# USER LOGIN
# ------------------------------------------------------------------
@app.route("/loginuser", methods=["GET", "POST"])
def loginuser():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        conn = get_user_connection()
        user = conn.execute(
            "SELECT * FROM users WHERE username = ? AND role = 'user'",
            (username,)
        ).fetchone()
        conn.close()

        if user and check_password_hash(user["password"], password):
            session["username"] = user["username"]
            session["role"] = user["role"]
            return redirect(url_for("usersearch_page"))
        else:
            flash("Invalid user username or password.")
            return redirect(url_for("loginuser"))

    return render_template("loginuser.html")


# ------------------------------------------------------------------
# ADMIN LOGIN
# ------------------------------------------------------------------
@app.route("/loginadmin", methods=["GET", "POST"])
def loginadmin():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        conn = get_user_connection()
        admin = conn.execute(
            "SELECT * FROM users WHERE username = ? AND role = 'admin'",
            (username,)
        ).fetchone()
        conn.close()

        if admin and check_password_hash(admin["password"], password):
            session["username"] = admin["username"]
            session["role"] = admin["role"]
            return redirect(url_for("admin_page"))
        else:
            flash("Invalid admin username or password.")
            return redirect(url_for("loginadmin"))

    return render_template("loginadmin.html")


# ------------------------------------------------------------------
# USER SEARCH
# ------------------------------------------------------------------
@app.route("/usersearch", methods=["GET", "POST"])
def usersearch_page():
    if "username" not in session or session.get("role") != "user":
        return redirect(url_for("loginuser"))

    query = ""
    filters = {
        "title": "",
        "authors": "",
        "year": "",
        "conference_id": ""
    }

    if request.method == "POST":
        query = request.form.get("query", "").strip()
        filters = {
            "title": request.form.get("title", "").strip(),
            "authors": request.form.get("authors", "").strip(),
            "year": request.form.get("year", "").strip(),
            "conference_id": request.form.get("conference_id", "").strip()
        }

        if not query and not any(filters.values()):
            flash("Please enter a search query or at least one filter.")
            return render_template("usersearch.html", query=query, filters=filters)

        try:
            # get_rag_answer now returns {"answer": str, "papers": list[dict]}
            result = get_rag_answer(query, top_k=10, filters=filters)
            return render_template(
                "usersearch.html",
                query=query,
                answer=result["answer"],
                papers=result["papers"],
                filters=filters
            )
        except Exception as e:
            flash(f"Search failed: {str(e)}")
            return render_template("usersearch.html", query=query, filters=filters)

    return render_template("usersearch.html", query=query, filters=filters)


# ------------------------------------------------------------------
# ADMIN DASHBOARD
# ------------------------------------------------------------------
@app.route("/admin")
def admin_page():
    if "username" not in session or session.get("role") != "admin":
        return redirect(url_for("loginadmin"))
    return render_template("admin.html")


# ------------------------------------------------------------------
# NO-CACHE HEADERS
# ------------------------------------------------------------------
@app.after_request
def add_no_cache_headers(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


# ------------------------------------------------------------------
# SESSION CHECK ROUTES
# ------------------------------------------------------------------
@app.route("/check-user-session")
def check_user_session():
    if "username" in session and session.get("role") == "user":
        return jsonify({"authenticated": True})
    return jsonify({"authenticated": False}), 401


@app.route("/check-admin-session")
def check_admin_session():
    if "username" in session and session.get("role") == "admin":
        return jsonify({"authenticated": True})
    return jsonify({"authenticated": False}), 401


# ------------------------------------------------------------------
# PAPERS API
# ------------------------------------------------------------------
@app.route("/api/papers", methods=["GET"])
def get_papers():
    if "username" not in session or session.get("role") != "admin":
        return jsonify({"success": False, "message": "Unauthorized"}), 403

    conn = get_research_connection()
    papers = conn.execute("""
        SELECT id, title, authors, year, abstract, conference_id, publisher, paper_url
        FROM papers
        ORDER BY id DESC
    """).fetchall()
    conn.close()

    return jsonify([dict(paper) for paper in papers])


@app.route("/api/papers", methods=["POST"])
def add_paper():
    if "username" not in session or session.get("role") != "admin":
        return jsonify({"success": False, "message": "Unauthorized"}), 403

    data = request.get_json()

    title = data.get("title", "").strip()
    authors = data.get("authors", "").strip()
    abstract = data.get("abstract", "").strip()
    conference_id = data.get("conference_id", "").strip()
    year = data.get("year", "").strip()
    publisher = data.get("publisher", "").strip()
    paper_url = data.get("paper_url", "").strip()

    if not title or not authors or not abstract or not conference_id or not year:
        return jsonify({"success": False, "message": "All required fields are required."}), 400

    conn = get_research_connection()

    if paper_exists(conn, title, authors, year):
        conn.close()
        return jsonify({"success": False, "message": "Paper already exists."}), 400

    try:
        cursor = conn.execute(
            """
            INSERT INTO papers (title, authors, year, abstract, conference_id, publisher, paper_url, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (title, authors, year, abstract, conference_id, publisher, paper_url, None)
        )
        conn.commit()
        paper_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({"success": False, "message": "Paper already exists."}), 400

    conn.close()

    try:
        update_paper_embedding(paper_id, abstract)
    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"Paper saved, but embedding generation failed: {str(e)}"
        }), 500

    return jsonify({"success": True, "message": "Paper added and indexed successfully."})


def _set_job(job_id, **kwargs):
    with _jobs_lock:
        _jobs[job_id].update(kwargs)


def _run_upload_job(job_id, filepath, filename, paper_url):
    """Background worker — runs the full upload pipeline and updates job state."""
    try:
        # Step 1: Extract text
        _set_job(job_id, step="Extracting text from file…")
        full_text = extract_text_from_file(filepath)
        if not full_text:
            _set_job(job_id, done=True, success=False,
                     message="Could not extract text from the uploaded file.")
            return

        txt_path = save_extracted_text(filename, full_text)
        txt_filename = os.path.basename(txt_path)

        # Step 2: Metadata extraction via Ollama
        _set_job(job_id, step="Extracting metadata with AI (this may take a moment)…")
        metadata = extract_metadata_with_rag(full_text, filename)

        title        = metadata["title"]
        authors      = metadata["authors"]
        year         = metadata["year"] if metadata["year"] else "Unknown"
        abstract     = metadata["abstract"]
        conference_id = metadata["conference_id"]
        publisher    = metadata["publisher"]

        if not title or not authors or not abstract or not conference_id:
            _set_job(job_id, done=True, success=False,
                     message="AI could not extract enough metadata from this file. "
                             "Try adding the paper manually.")
            return

        # Step 3: Duplicate check + DB insert
        _set_job(job_id, step="Saving paper to database…")
        conn = get_research_connection()

        if paper_exists(conn, title, authors, year):
            conn.close()
            _set_job(job_id, done=True, success=False,
                     message=f"Paper already exists: '{title}' by {authors} ({year}).")
            return

        try:
            cursor = conn.execute(
                """
                INSERT INTO papers (title, authors, year, abstract, conference_id,
                                    publisher, paper_url, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (title, authors, year, abstract, conference_id,
                 publisher, paper_url, None)
            )
            conn.commit()
            paper_id = cursor.lastrowid
        except sqlite3.IntegrityError:
            conn.close()
            _set_job(job_id, done=True, success=False, message="Paper already exists.")
            return

        conn.close()

        # Step 4: Generate embedding
        _set_job(job_id, step="Generating search embedding…")
        try:
            update_paper_embedding(paper_id, abstract)
        except Exception as e:
            _set_job(job_id, done=True, success=False,
                     message=f"Paper saved but embedding failed: {e}")
            return

        # Step 5: CSV bookkeeping (non-fatal)
        _set_job(job_id, step="Finalising…")
        try:
            append_to_csv(metadata, txt_filename)
        except Exception as e:
            print(f"Warning: could not write CSV row: {e}")

        _set_job(job_id, done=True, success=True,
                 message="Paper uploaded, metadata extracted, and indexed successfully.",
                 paper={
                     "id": paper_id,
                     "title": title,
                     "authors": authors,
                     "year": year,
                     "conference_id": conference_id,
                     "publisher": publisher,
                     "paper_url": paper_url,
                 })

    except Exception as e:
        _set_job(job_id, done=True, success=False,
                 message=f"Unexpected error: {e}")


@app.route("/api/upload-paper", methods=["POST"])
def upload_paper():
    if "username" not in session or session.get("role") != "admin":
        return jsonify({"success": False, "message": "Unauthorized"}), 403

    paper_url = request.form.get("paper_url", "").strip()
    file = request.files.get("file")

    if not file:
        return jsonify({"success": False, "message": "Please upload a file."}), 400

    if not allowed_file(file.filename):
        return jsonify({"success": False, "message": "Only PDF, TXT and DOCX files are allowed."}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    # Create a job record and spin up the background thread
    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _jobs[job_id] = {
            "step": "Starting…",
            "done": False,
            "success": False,
            "message": "",
            "paper": None,
        }

    t = threading.Thread(
        target=_run_upload_job,
        args=(job_id, filepath, filename, paper_url),
        daemon=True,
    )
    t.start()

    return jsonify({"success": True, "job_id": job_id})


@app.route("/api/upload-job/<job_id>", methods=["GET"])
def upload_job_status(job_id):
    if "username" not in session or session.get("role") != "admin":
        return jsonify({"success": False, "message": "Unauthorized"}), 403

    with _jobs_lock:
        job = _jobs.get(job_id)

    if job is None:
        return jsonify({"success": False, "message": "Job not found."}), 404

    return jsonify({
        "done":    job["done"],
        "success": job["success"],
        "step":    job["step"],
        "message": job["message"],
        "paper":   job["paper"],
    })


# legacy return kept for reference — replaced by job route above
def _upload_paper_legacy_return(paper_id, title, authors, year,
                                conference_id, publisher, paper_url):
    return jsonify({
        "success": True,
        "message": "Paper uploaded, metadata extracted, and indexed successfully.",
        "paper": {
            "id": paper_id,
            "title": title,
            "authors": authors,
            "year": year,
            "conference_id": conference_id,
            "publisher": publisher,
            "paper_url": paper_url
        }
    })


# ------------------------------------------------------------------
# EDIT PAPER
# ------------------------------------------------------------------
@app.route("/edit-paper/<int:paper_id>")
def edit_paper_page(paper_id):
    if "username" not in session or session.get("role") != "admin":
        return redirect(url_for("loginadmin"))

    conn = get_research_connection()
    paper = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
    conn.close()

    if paper is None:
        return "Paper not found", 404

    return render_template("editpaper.html", paper=paper)


@app.route("/update-paper/<int:paper_id>", methods=["POST"])
def update_paper(paper_id):
    if "username" not in session or session.get("role") != "admin":
        return redirect(url_for("loginadmin"))

    title = request.form.get("title", "").strip()
    authors = request.form.get("authors", "").strip()
    abstract = request.form.get("abstract", "").strip()
    conference_id = request.form.get("conference_id", "").strip()
    year = request.form.get("year", "").strip()
    publisher = request.form.get("publisher", "").strip()
    paper_url = request.form.get("paper_url", "").strip()

    if not title or not authors or not abstract or not conference_id or not year:
        return "All required fields are required.", 400

    conn = get_research_connection()

    duplicate_row = conn.execute("""
        SELECT id
        FROM papers
        WHERE lower(trim(title)) = lower(trim(?))
          AND lower(trim(authors)) = lower(trim(?))
          AND trim(year) = trim(?)
          AND id != ?
        LIMIT 1
    """, (title, authors, year, paper_id)).fetchone()

    if duplicate_row is not None:
        conn.close()
        return "Another paper with the same title, authors, and year already exists.", 400

    cursor = conn.execute(
        """
        UPDATE papers
        SET title = ?, authors = ?, year = ?, abstract = ?, conference_id = ?, publisher = ?, paper_url = ?
        WHERE id = ?
        """,
        (title, authors, year, abstract, conference_id, publisher, paper_url, paper_id)
    )
    conn.commit()
    conn.close()

    if cursor.rowcount == 0:
        return "Paper not found.", 404

    try:
        update_paper_embedding(paper_id, abstract)
    except Exception as e:
        return f"Paper updated, but embedding refresh failed: {str(e)}", 500

    return redirect(url_for("admin_page"))


@app.route("/api/papers/<int:paper_id>", methods=["DELETE"])
def delete_paper(paper_id):
    if "username" not in session or session.get("role") != "admin":
        return jsonify({"success": False, "message": "Unauthorized"}), 403

    conn = get_research_connection()
    cursor = conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))
    conn.commit()
    conn.close()

    if cursor.rowcount == 0:
        return jsonify({"success": False, "message": "Paper not found."}), 404

    invalidate_search_cache()

    return jsonify({"success": True, "message": "Paper deleted successfully."})


# ------------------------------------------------------------------
# PAPER DETAIL PAGES
# ------------------------------------------------------------------
@app.route("/paper/<int:paper_id>")
def paper_detail(paper_id):
    if "username" not in session or session.get("role") != "user":
        return redirect(url_for("loginuser"))

    conn = get_research_connection()
    paper = conn.execute("""
        SELECT id, title, authors, year, abstract, conference_id, publisher, paper_url
        FROM papers
        WHERE id = ?
    """, (paper_id,)).fetchone()
    conn.close()

    if paper is None:
        return "Paper not found", 404

    return render_template("paper_full_view.html", paper=paper)


@app.route("/paper/<int:paper_id>/json")
def paper_detail_json(paper_id):
    if "username" not in session or session.get("role") != "user":
        return jsonify({"error": "Unauthorized"}), 401

    conn = get_research_connection()
    paper = conn.execute("""
        SELECT id, title, authors, year, abstract, conference_id, publisher, paper_url
        FROM papers
        WHERE id = ?
    """, (paper_id,)).fetchone()
    conn.close()

    if paper is None:
        return jsonify({"error": "Paper not found"}), 404

    return jsonify({
        "id": paper["id"],
        "title": paper["title"],
        "authors": paper["authors"],
        "year": paper["year"],
        "abstract": paper["abstract"],
        "conference_id": paper["conference_id"],
        "publisher": paper["publisher"],
        "paper_url": paper["paper_url"] if paper["paper_url"] else ""
    })


@app.route("/paper/<int:paper_id>/view")
def paper_full_view(paper_id):
    if "username" not in session or session.get("role") != "user":
        return redirect(url_for("loginuser"))

    conn = get_research_connection()
    paper = conn.execute("""
        SELECT id, title, authors, year, abstract, conference_id, publisher, paper_url
        FROM papers
        WHERE id = ?
    """, (paper_id,)).fetchone()
    conn.close()

    if paper is None:
        return "Paper not found", 404

    return render_template("paper_full_view.html", paper=paper)


# ------------------------------------------------------------------
# LOGOUT
# ------------------------------------------------------------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("main_page"))


if __name__ == "__main__":
    init_db()

    add_user("user1", "user123", "user")
    add_user("admin1", "admin123", "admin")

    # Warm up embedding model before first request
    preload_rag_models()

    app.run(debug=False, use_reloader=False)
