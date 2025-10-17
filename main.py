import streamlit as st
from langchain_ollama.llms import OllamaLLM
from langchain.prompts import PromptTemplate
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_core.output_parsers import StrOutputParser
from pypdf import PdfReader
from chromadb import PersistentClient
from sqlalchemy import create_engine, text
import pandas as pd
import json
from datetime import datetime
import os
import re
import time
from urllib.parse import quote_plus
from typing import Callable, Optional
from utils import render_join_hints
import pandas as pd
import numpy as np

def test_connection(uri: str) -> tuple[bool, str]:
    if not uri:
        return False, "Empty connection URI"
    try:
        engine = create_engine(uri)
        with engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
        return True, "Connection successful"
    except Exception as e:
        return False, str(e)

from vector_manager import VectorDBManager

# -----------------------------
# Unified Vector Store Manager (moved to vector_manager.py)
# -----------------------------
class VectorDBManager(VectorDBManager):
    def __init__(self, db_path: str,
                 schema_collection: str = "schema_collection",
                 query_collection: str = "user_query_collection"):
        super().__init__(db_path, schema_collection, query_collection)

    # ---- Safe helpers to avoid Chroma "Nothing found on disk" errors ----
    def _recreate_schema_store(self):
        return super()._recreate_schema_store()

    def _recreate_query_store(self):
        return super()._recreate_query_store()

    def _safe_get_meta(self, store, recreate: Optional[Callable] = None) -> dict | None:
        return super()._safe_get_meta(store, recreate)

    def _safe_similarity_search(self, store, text: str, k: int, recreate: Optional[Callable] = None):
        return super()._safe_similarity_search(store, text, k, recreate)

    def ingest_schema(self, schema_text: str, force: bool = False):
        return super().ingest_schema(schema_text, force)
    
    def _parse_schema_into_chunks(self, schema_text: str) -> list[str]:
        return super()._parse_schema_into_chunks(schema_text)

    def retrieve_schema_context(self, question: str, top_k: int = 5) -> str:
        return super().retrieve_schema_context(question, top_k)
    
    def get_schema_summary(self) -> str:
        return super().get_schema_summary()

    def retrieve_query_context(self, question: str, top_k: int = 6) -> str:
        return super().retrieve_query_context(question, top_k)

    def save_feedback(self, question: str, sql: str, feedback: str):
        return super().save_feedback(question, sql, feedback)
    
    def get_positive_examples(self, question: str, top_k: int = 3) -> str:
        return super().get_positive_examples(question, top_k)


# -----------------------------
# 1 Streamlit UI
# -----------------------------
st.set_page_config(page_title="NL SQL Generator", layout="wide")
st.title(" 📝Natural Language to SQL Generator")

# Sidebar pins renderer (placed before usage)
def render_sidebar_pins():
    st.subheader("Saved Pins")
    if "pins" not in st.session_state:
        try:
            with open("pins.json", "r", encoding="utf-8") as f:
                st.session_state.pins = json.load(f)
        except Exception:
            st.session_state.pins = []
    if not st.session_state.pins:
        st.caption("No pins yet. Pin results from the Query Runner.")
        return
    
    # Categorize pins automatically based on content
    def detect_category(pin: dict) -> str:
        """Detect category based on SQL content and question text"""
        sql = (pin.get("sql") or "").lower()
        question = (pin.get("question") or "").lower()
        name = (pin.get("name") or "").lower()
        text = f"{sql} {question} {name}"
        
        # Define category keywords
        categories = {
            "💰Sales": ["sale", "revenue", "income", "profit", "customer", "order", "transaction", "payment", "invoice"],
            "📦Products":["product", "item", "inventory", "stock", "catalog", "category", "brand", "manufacturer"],
            "👤Users": ["user", "customer", "client", "account", "profile", "login", "registration"],
            "📊Analytics": ["report", "analysis", "statistics", "metric", "dashboard", "summary", "aggregate"],
            "🔧Operations": ["operation", "process", "workflow", "task", "activity", "log", "audit"],
            "💰Finance": ["financial", "budget", "cost", "expense", "accounting", "balance", "fund"],
            "👥HR": ["employee", "staff", "personnel", "department", "salary", "payroll", "attendance"],
            "🎯Marketing": ["marketing", "campaign", "promotion", "advertisement", "lead", "conversion"]
        }
        
        # Count keyword matches for each category
        category_scores = {}
        for category, keywords in categories.items():
            score = sum(1 for keyword in keywords if keyword in text)
            if score > 0:
                category_scores[category] = score
        
        # Return category with highest score, or "General" if no matches
        if category_scores:
            return max(category_scores, key=category_scores.get)
        return "⚙️General"
    
    # Group pins by category
    pins_by_category = {}
    for pin in st.session_state.pins:
        category = detect_category(pin)
        if category not in pins_by_category:
            pins_by_category[category] = []
        pins_by_category[category].append(pin)
    
    # Display categorized pins
    def _pin_title(p: dict) -> str:
        name = (p.get("name") or "").strip()
        q = (p.get("question") or "").strip()
        fallback = f"{p.get('timestamp', '')} | {p.get('database', '')}"
        return name or q or fallback
    
    # Sort categories alphabetically
    for category in sorted(pins_by_category.keys()):
        pins = pins_by_category[category]
        with st.expander(f"{category} ({len(pins)})", expanded=True):
            for pin in pins:
                title = _pin_title(pin)
                if st.button(title, key=f"pin_view_{pin['id']}"):
                    st.session_state.selected_pin_id = pin["id"]


# -----------------------------
# Sidebar: DB config + Schema upload
# -----------------------------
with st.sidebar:
    with st.expander("Configuration", expanded=True):
        Database = st.selectbox("Select Database", ["SQLite", "PostgreSQL", "MySQL", "SQL Server"], index=0)
        
        # Database-specific configuration in a cleaner format
        if Database == "SQLite":
            st.markdown("**SQLite Configuration**")
            sqlite_db_path = st.text_input("Database file path", value="example.db", help="Path to your .db file")
            connection_uri = f"sqlite:///{sqlite_db_path}" if sqlite_db_path else ""
            
        elif Database == "PostgreSQL":
            st.markdown("**PostgreSQL Configuration**")
            pg_host = st.text_input("Host", value="localhost")
            pg_port = st.text_input("Port", value="5432")
            pg_user = st.text_input("Username", value="user")
            pg_password = st.text_input("Password", type="password", value="pass")
            pg_db = st.text_input("Database", value="db")
            connection_uri = f"postgresql+psycopg2://{pg_user}:{pg_password}@{pg_host}:{pg_port}/{pg_db}" if all([pg_host, pg_port, pg_user, pg_password, pg_db]) else ""
            
        elif Database == "MySQL":
            st.markdown("**MySQL Configuration**")
            mysql_host = st.text_input("Host", value="localhost")
            mysql_port = st.text_input("Port", value="3306")
            mysql_user = st.text_input("Username", value="user")
            mysql_password = st.text_input("Password", type="password", value="pass")
            mysql_db = st.text_input("Database", value="db")
            connection_uri = f"mysql+pymysql://{mysql_user}:{mysql_password}@{mysql_host}:{mysql_port}/{mysql_db}" if all([mysql_host, mysql_port, mysql_user, mysql_password, mysql_db]) else ""
            
        else:  # SQL Server
            st.markdown("**SQL Server Configuration**")
            connection_type = st.selectbox("Connection Type", ["LocalDB", "Full SQL Server"])
            
            if connection_type == "LocalDB":
                st.info("Using SQL Server LocalDB - no server configuration needed")
                db_name = st.text_input("Database Name", value="EmployeeDB")
                connection_uri = f"mssql+pyodbc://@(LocalDB)\\MSSQLLocalDB/{db_name}?driver=ODBC+Driver+17+for+SQL+Server&Trusted_Connection=yes" if db_name else ""
            else:
                # Full SQL Server configuration
                auth_mode = st.selectbox("Authentication", ["Username/Password", "Windows Auth"])
                driver_choice = st.selectbox("ODBC Driver", ["ODBC Driver 18 for SQL Server", "ODBC Driver 17 for SQL Server"], index=1)
                host = st.text_input("Host", value="localhost")
                port = st.text_input("Port", value="1433")
                db = st.text_input("Database", value="EmployeeDB")
                trust_cert = st.checkbox("Trust server certificate", value=True)

                if auth_mode == "Username/Password":
                    user = st.text_input("Username")
                    password = st.text_input("Password", type="password")
                    if user and password and host and db:
                        connection_uri = f"mssql+pyodbc://{user}:{quote_plus(password)}@{host}:{port}/{db}?driver={driver_choice.replace(' ', '+')}"
                    else:
                        connection_uri = ""
                else:
                    # Windows authentication (Trusted_Connection)
                    if host and db:
                        connection_uri = f"mssql+pyodbc://@{host}:{port}/{db}?driver={driver_choice.replace(' ', '+')}&Trusted_Connection=yes"
                    else:
                        connection_uri = ""

                if connection_uri and trust_cert:
                    sep = '&' if '?' in connection_uri else '?'
                    if "TrustServerCertificate=" not in connection_uri:
                        connection_uri = f"{connection_uri}{sep}TrustServerCertificate=yes"

        uploaded_file = st.file_uploader("Upload schema (.txt or .pdf)", type=["txt", "pdf"])
        strict_mode = st.checkbox("Strict mode (require schema to generate)", value=False)

        # Test connection button
        if 'connection_uri' in locals() and connection_uri:
            if st.button("Test connection"):
                ok, msg = test_connection(connection_uri)
                if ok:
                    st.success(msg)
                else:
                    st.error(f"Connection failed: {msg}")

    st.divider()
    # Saved Pins moved to dedicated renderer after helpers are defined
    render_sidebar_pins()

schema_text = ""
if uploaded_file is not None:
    if uploaded_file.type == "application/pdf":
        pdf_reader = PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            schema_text += page.extract_text() + "\n"
    else:
        schema_text = uploaded_file.read().decode("utf-8")

if not schema_text:
    st.info("Upload a schema in the sidebar to enable better SQL generation.")

# -----------------------------
# 2 Initialize Ollama LLM (with session state caching)
# -----------------------------
if "llm" not in st.session_state:
    with st.spinner("Initializing AI model..."):
        st.session_state.llm = OllamaLLM(model="mistral", temperature=0.2)
llm = st.session_state.llm

prompt_template = """\
You are an expert SQL Server query generator.
Given a database SCHEMA and a user QUESTION, generate a single, syntactically correct, and optimized SQL query using ONLY the provided tables and columns. Use exact names; never guess.

RULES:
- Use only tables/columns from SCHEMA. Do not use columns not shown.
- Use JOINs as needed, following provided relationships below.
- List columns explicitly—do not use SELECT *.
- Prefer WHERE Active = 1 for "active" filters if that column exists.
- Use correct SQL Server syntax (TOP n, GETDATE(), DATEPART, etc.).
- If question can't be answered, return: SCHEMA MISMATCH.
- Explain nothing; only output the SQL query.

SCHEMA: {schema}
TABLES (allowed only): {tables}
RELATIONSHIPS: {relationships}
EXAMPLES: {examples}
QUESTION: {question}

SQL:"""

# Helper to extract relationships from schema text
import re
def extract_relationships(schema_text: str) -> str:
    lines = []
    for line in schema_text.split("\n"):
        # Relationship lines like '- TableA.FK (FK) references TableB.PK (PK)'
        m = re.match(r'[ -]*(\w+\.\w+).*references[ ]+(\w+)\.(\w+)', line, re.IGNORECASE)
        if m:
            lines.append(f"{m.group(1)} → {m.group(2)}.{m.group(3)}")
    return "\n".join(lines) or "(none)"

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["schema", "question", "database", "examples", "tables", "relationships"]
)

chain = prompt | llm | StrOutputParser()

# -----------------------------
# 3 Vector DB Manager (with session state caching)
# -----------------------------
if "db_manager" not in st.session_state:
    with st.spinner("Initializing vector database..."):
        st.session_state.db_manager = VectorDBManager("chromadb")

db_manager = st.session_state.db_manager

# Ingest schema once file is uploaded (with caching)
if schema_text and "schema_ingested" not in st.session_state:
    with st.spinner("Processing schema..."):
        db_manager.ingest_schema(schema_text, force=True)
        st.session_state.schema_ingested = True


# -----------------------------
# Helper: generate with self-consistency + validation
# -----------------------------
def _schema_allowed_tables(schema_text: str) -> str:
    try:
        table_map = parse_schema_tables_and_columns(schema_text)
        if not table_map:
            return ""
        return ", ".join(sorted(name for name in table_map.keys()))
    except Exception:
        return ""


def generate_best_sql(user_question: str, database: str, schema_text: str) -> str:
    """Generate multiple candidates, validate against schema, and pick the first valid. Do NOT autocorrect columns/tables to better spelling—only use names exactly as found in the schema. If no valid query is possible, return an ERROR string."""
    schema_context = db_manager.retrieve_schema_context(user_question, top_k=5) or db_manager.get_schema_summary()
    examples = db_manager.get_positive_examples(user_question)
    # Add robust few-shot examples for analytical queries if no matches were found in vector DB
    if not examples:
        # Format: English question followed by SQL (SQL Server dialect)
        examples = '''
Q: Show Total Hold Cleaning Costs month-wise in 2024 only for the months where budget was exceeded.
A: SELECT MONTH(VesselVoyageCompletedDate) AS [Month], SUM(HCEActual) AS Total_Actual, SUM(HCEBudget) AS Total_Budget
   FROM Voyages
   WHERE YEAR(VesselVoyageCompletedDate) = 2024
   GROUP BY MONTH(VesselVoyageCompletedDate)
   HAVING SUM(HCEActual) > SUM(HCEBudget)
   ORDER BY [Month];

Q: List all Cargoes that failed hold cleaning in 2024 with failure count.
A: SELECT c.CargoName, COUNT(*) AS FailureCount
   FROM HoldCleaningDetails h
   JOIN Cargoes c ON h.CargoId = c.CargoId
   WHERE h.CleaningStatus = 'Failed' AND YEAR(h.CreatedDate) = 2024
   GROUP BY c.CargoName
   ORDER BY FailureCount DESC;

Q: List all costs incurred in 2024 include Idle time, idle bunker, shore cleaning gang, hold advisory, cleaning equipment, chemicals, consumables etc in order of lowest to highest.
A: SELECT 'Idle Time Cost' AS CostType, SUM(ITCActual) AS TotalCost FROM Voyages WHERE YEAR(VesselVoyageCompletedDate) = 2024
   UNION ALL
   SELECT 'Idle Bunker Cost', SUM(ITBActual) FROM Voyages WHERE YEAR(VesselVoyageCompletedDate) = 2024
   UNION ALL
   SELECT 'Shore Cleaning Gang', SUM(SCGActual) FROM Voyages WHERE YEAR(VesselVoyageCompletedDate) = 2024
   UNION ALL
   SELECT 'Hold Advisory', SUM(SHAActual) FROM Voyages WHERE YEAR(VesselVoyageCompletedDate) = 2024
   UNION ALL
   SELECT 'Cleaning Equipment', SUM(HCEActual) FROM Voyages WHERE YEAR(VesselVoyageCompletedDate) = 2024
   UNION ALL
   SELECT 'Chemicals', SUM(HCCActual) FROM Voyages WHERE YEAR(VesselVoyageCompletedDate) = 2024
   UNION ALL
   SELECT 'Consumables', SUM(HCXActual) FROM Voyages WHERE YEAR(VesselVoyageCompletedDate) = 2024
   ORDER BY TotalCost ASC;
'''
    tables_list = _schema_allowed_tables(schema_text)
    join_hints = render_join_hints(schema_text)
    relationships_desc = extract_relationships(schema_text)

    temperatures = [0.0, 0.2, 0.4]
    error_to_display = ''
    for t in temperatures:
        prev_llm = st.session_state.llm
        st.session_state.llm = OllamaLLM(model="mistral", temperature=t)
        candidate = (prompt | st.session_state.llm | StrOutputParser()).invoke({
            "schema": schema_context,
            "database": database,
            "question": user_question,
            "examples": examples,
            "tables": tables_list + ("\nJOIN HINTS:\n" + join_hints if join_hints else ""),
            "relationships": relationships_desc,
        })
        st.session_state.llm = prev_llm
        candidate = clean_sql_output(candidate)
        candidate, error = process_llm_output(candidate)
        if error:
            continue
        if schema_text:
            ok, verr = validate_sql_against_schema(candidate, schema_text)
            if ok:
                return candidate
            else:
                error_to_display = verr
        else:
            return candidate
    # If no valid query was generated, return the error explanation string (not SQL)
    return f"ERROR: Invalid SQL generated. Details: {error_to_display or 'Unknown error.'}"

# -----------------------------
# 4 Query Safety Check
# -----------------------------
def contains_forbidden_statements(sql_query):
    return bool(re.search(r"\b(DELETE|TRUNCATE|DROP|ALTER|UPDATE|INSERT)\b", sql_query, re.IGNORECASE))

def process_llm_output(sql_query):
    if contains_forbidden_statements(sql_query):
        return None, "Query contains forbidden commands."
    return sql_query, None

def clean_sql_output(sql_query: str) -> str:
    sql_query = sql_query.replace("<s>", "").replace("</s>", "").strip()
    sql_query = re.sub(r"```sql|```", "", sql_query).strip()
    return sql_query

def parse_schema_tables_and_columns(schema_text: str) -> dict[str, set[str]]:
    """Parse schema to extract tables and their columns"""
    tables = {}
    current_table = None
    
    for line in schema_text.split('\n'):
        line = line.strip()
        if line.startswith('Table:'):
            current_table = line.replace('Table:', '').strip()
            tables[current_table.lower()] = set()
        elif current_table and line.startswith('- ') and ':' in line:
            # Extract column name from "- ColumnName: type ..." format
            col_part = line[2:].split(':', 1)[0].strip()
            if col_part and not col_part.lower() in ['columns', 'relationship', 'relationships']:
                tables[current_table.lower()].add(col_part)
    
    return tables

def extract_sql_tables_and_columns(sql_query: str) -> tuple[set[str], set[str]]:
    """Extract table and column references from SQL query"""
    # Extract tables
    table_pattern = r'\bFROM\s+(\w+)|JOIN\s+(\w+)'
    tables = set()
    for match in re.finditer(table_pattern, sql_query, re.IGNORECASE):
        table1, table2 = match.groups()
        if table1:
            tables.add(table1.lower())
        if table2:
            tables.add(table2.lower())
    
    # Extract qualified columns (table.column)
    qualified_cols = set()
    for match in re.finditer(r'\b([A-Za-z_][\w]*)\.([A-Za-z_][\w]*)', sql_query):
        table, col = match.groups()
        qualified_cols.add((table.lower(), col))
    
    return tables, qualified_cols

def validate_sql_against_schema(sql_query: str, schema_text: str) -> tuple[bool, str]:
    """Enhanced validation to check if SQL uses valid tables and columns from schema"""
    if not sql_query or not schema_text:
        return True, ""
    
    try:
        # Parse schema
        schema_tables = parse_schema_tables_and_columns(schema_text)
        
        # Extract SQL elements
        sql_tables, qualified_cols = extract_sql_tables_and_columns(sql_query)
        
        # Validate tables
        missing_tables = sql_tables - set(schema_tables.keys())
        if missing_tables:
            return False, f"Tables not found in schema: {', '.join(sorted(missing_tables))}"
        
        # Validate qualified columns
        invalid_cols = []
        for table, col in qualified_cols:
            if table in schema_tables and col not in schema_tables[table]:
                invalid_cols.append(f"{table}.{col}")
        
        if invalid_cols:
            return False, f"Columns not found in schema: {', '.join(sorted(invalid_cols))}"
        
        return True, ""
    except Exception as e:
        return True, f"Validation error: {str(e)}"

# -----------------------------
# 4.1 Auto-correct invalid table/column names
# -----------------------------
def _normalize_name(name: str) -> str:
    return name.strip().lower()

def build_schema_lookup(schema_text: str) -> dict[str, set[str]]:
    try:
        return parse_schema_tables_and_columns(schema_text)
    except Exception:
        return {}

def _closest(target: str, candidates: list[str]) -> str | None:
    try:
        import difflib
        match = difflib.get_close_matches(target, candidates, n=1, cutoff=0.6)
        return match[0] if match else None
    except Exception:
        return None

def suggest_name_corrections(sql_query: str, schema_text: str) -> dict:
    """Suggest closest table/column names present in schema for invalid references.
    Returns a dict with keys: table_renames {wrong->correct}, column_renames {(table, wrong)->correct}
    """
    suggestions = {"table_renames": {}, "column_renames": {}}
    if not sql_query or not schema_text:
        return suggestions

    schema_tables = build_schema_lookup(schema_text)
    all_tables = list(schema_tables.keys())
    sql_tables, qualified_cols = extract_sql_tables_and_columns(sql_query)

    # Table suggestions
    for t in sql_tables:
        if t not in schema_tables:
            close = _closest(t, all_tables)
            if close and close != t:
                suggestions["table_renames"][t] = close

    # Column suggestions
    for t, col in qualified_cols:
        if t in schema_tables and col not in schema_tables[t]:
            close = _closest(col, list(schema_tables[t]))
            if close and close != col:
                suggestions["column_renames"][(t, col)] = close

    return suggestions

def apply_name_corrections(sql_query: str, suggestions: dict) -> str:
    """Apply suggested table/column renames conservatively using regex word boundaries."""
    if not suggestions:
        return sql_query
    corrected = sql_query
    # Replace qualified columns first to avoid accidental table-only changes breaking patterns
    for (t, wrong_col), right_col in suggestions.get("column_renames", {}).items():
        # Replace patterns like t.wrong_col (case-insensitive)
        pattern = rf"\b{re.escape(t)}\.{re.escape(wrong_col)}\b"
        corrected = re.sub(pattern, f"{t}.{right_col}", corrected, flags=re.IGNORECASE)

    # Replace table names in FROM/JOIN clauses only
    for wrong_table, right_table in suggestions.get("table_renames", {}).items():
        # FROM wrong_table -> FROM right_table
        corrected = re.sub(rf"(\bFROM\s+)\b{re.escape(wrong_table)}\b", rf"\1{right_table}", corrected, flags=re.IGNORECASE)
        # JOIN wrong_table -> JOIN right_table
        corrected = re.sub(rf"(\bJOIN\s+)\b{re.escape(wrong_table)}\b", rf"\1{right_table}", corrected, flags=re.IGNORECASE)

    return corrected

PINS_FILE = "pins.json"

def load_pins() -> list:
    try:
        with open(PINS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []

def make_json_serializable(obj):
    if isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_json_serializable(v) for v in obj]
    elif isinstance(obj, (pd.Timestamp, pd.Timedelta)):
        return str(obj)
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, (np.generic,)):
        return obj.item()
    else:
        return obj


def save_pins(pins: list) -> None:
    pins_serializable = make_json_serializable(pins)
    with open(PINS_FILE, "w", encoding="utf-8") as f:
        json.dump(pins_serializable, f, ensure_ascii=False, indent=2)

def get_engine(uri: str):
    if not uri:
        return None
    try:
        engine = create_engine(uri)
        return engine
    except Exception:
        return None

def run_sql_query(engine, sql: str) -> pd.DataFrame | None:
    if engine is None or not sql:
        return None
    try:
        with engine.connect() as conn:
            df = pd.read_sql_query(text(sql), conn)
        return df
    except Exception as e:
        st.error(f"Execution error: {e}")
        return None

# Session state
if "generated_sql" not in st.session_state:
    st.session_state.generated_sql = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "pins" not in st.session_state:
    st.session_state.pins = load_pins()
if "query_cache" not in st.session_state:
    st.session_state.query_cache = {}
if "last_user_question" not in st.session_state:
    st.session_state.last_user_question = ""
if "pin_name" not in st.session_state:
    st.session_state.pin_name = ""
if "selected_pin_id" not in st.session_state:
    st.session_state.selected_pin_id = None

# -----------------------------
# Tabs: Builder | Runner | Pinned Result
# -----------------------------
tab1, tab2, tab3 = st.tabs(["Query Builder", "Query Runner", "Pinned Result"])

with tab1:
    st.subheader("Build SQL from Natural Language")
    user_question = st.text_input("Ask a question about your data")
    c1, c2 = st.columns([1, 1])
    with c1:
        generate_clicked = st.button("Generate SQL", type="primary")
    with c2:
        clear_clicked = st.button("Clear")

    if clear_clicked:
        st.session_state.generated_sql = ""

    if generate_clicked and user_question:
        if 'strict_mode' in locals() and strict_mode and not schema_text:
            st.warning("Strict mode is enabled. Please upload a schema before generating SQL.")
        else:
            cache_key = f"{user_question}_{Database}"
            if cache_key in st.session_state.query_cache:
                st.success("Using cached result!")
                sql_query = st.session_state.query_cache[cache_key]
            else:
                start_time = time.time()
                with st.spinner("Generating SQL..."):
                    context_start = time.time()
                    sql_query = generate_best_sql(user_question, Database, schema_text)
                    context_time = time.time() - context_start
                llm_time = 0.0
                total_time = time.time() - start_time
                st.info(f"⚡ Generated in {total_time:.2f}s (Context: {context_time:.2f}s, LLM: {llm_time:.2f}s)")
                st.session_state.query_cache[cache_key] = sql_query
            st.session_state.generated_sql = sql_query
            st.session_state.last_user_question = user_question
            st.session_state.query_cache[cache_key] = sql_query

    st.markdown("**Generated SQL**")
    st.code(st.session_state.generated_sql or "-- SQL will appear here --", language="sql")

    # Debug panel
    #with st.expander("Debug Output (for developers)"):
    #    st.write("Question:", user_question)
    #    st.code(st.session_state.generated_sql, language="sql")
    #    if st.session_state.generated_sql:
    #        try:
    #            tables, qualified_cols = extract_sql_tables_and_columns(st.session_state.generated_sql)
    #            st.write("Tables used:", tables)
    #            st.write("Columns used:", qualified_cols)
    #            ok, err = validate_sql_against_schema(st.session_state.generated_sql, schema_text)
    #            st.write("Validation Result:", "✅ Pass" if ok else f"❌ Fail: {err}")
    #        except Exception as e:
    #            st.warning(f"Debug panel error: {e}")

    if st.session_state.generated_sql:
        cfb1, cfb2 = st.columns([1, 1])
        with cfb1:
            correct_btn = st.button("Looks correct ✅")
        with cfb2:
            incorrect_btn = st.button("Incorrect — regenerate 🔁")

        if correct_btn and user_question:
            db_manager.save_feedback(user_question, st.session_state.generated_sql, "Correct")
            st.success("Thanks! Marked as correct.")

        if incorrect_btn and user_question:
            db_manager.save_feedback(user_question, st.session_state.generated_sql, "Incorrect")
            with st.spinner("Regenerating SQL..."):
                regenerated_sql = generate_best_sql(user_question, Database, schema_text)
                st.session_state.generated_sql = regenerated_sql
                st.session_state.query_cache[f"{user_question}_{Database}"] = regenerated_sql
                st.info("Regenerated. Review the updated SQL above.")

        st.info("Switch to 'Query Runner' to execute this SQL.")

with tab2:
    st.subheader("Run SQL and Visualize Results")
    sql_text = st.text_area("SQL to execute", value=st.session_state.generated_sql, height=160)
    # Optional name for the pin
    default_pin_name = st.session_state.last_user_question or st.session_state.pin_name
    st.session_state.pin_name = st.text_input("Pin name (optional)", value=default_pin_name)
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        run_clicked = st.button("Run Query", type="primary")
    with c2:
        pin_clicked = st.button("Pin Result")
    with c3:
        refresh_pins_clicked = st.button("Refresh Pins")

    engine = get_engine(connection_uri)
    if connection_uri and engine is None:
        ok, msg = test_connection(connection_uri)
        if not ok:
            st.warning(f"Invalid or unsupported connection. Details: {msg}")

    # Block execution if SQL is invalid (starts with ERROR)
    if run_clicked:
        if sql_text.strip().startswith("ERROR: Invalid SQL generated."):
            st.error(sql_text.strip())
        else:
            exec_sql = sql_text.strip()
            # Validate and auto-correct before execution
            if schema_text:
                ok_run, err_run = validate_sql_against_schema(exec_sql, schema_text)
                if not ok_run and err_run:
                    sugg_run = suggest_name_corrections(exec_sql, schema_text)
                    corrected_run = apply_name_corrections(exec_sql, sugg_run)
                    ok_corr, err_corr = validate_sql_against_schema(corrected_run, schema_text)
                    if ok_corr:
                        st.info("Applied auto-corrections before execution.")
                        exec_sql = corrected_run
                    else:
                        st.error(f"SCHEMA MISMATCH: {err_run}")
                        exec_sql = None
            if exec_sql:
                with st.spinner("Executing query..."):
                    df = run_sql_query(engine, exec_sql)
           
        # There is a minor potential problem with this code: if the query returns an empty DataFrame (i.e., no rows or no columns),
        # the chart-building section is skipped (which may be what you intended). 
        # However, if the DataFrame has no numeric columns, 'num_cols' will be empty, so the y_col selector falls back to 'all_cols', 
        # which could allow users to select non-numeric columns for the Y axis, which may cause an error in chart rendering.
        # To make this more robust, you could warn the user or disable the chart if there are no suitable numeric columns.

        if df is not None:
            st.session_state.last_result = df
            st.success(f"Returned {len(df)} rows × {len(df.columns)} columns")

            res_tab_table, res_tab_chart = st.tabs(["Table", "Chart"]) 
            with res_tab_table:
                st.dataframe(df, use_container_width=True)
            with res_tab_chart:
                st.markdown("**Build a chart**")
                if not df.empty:
                    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                    all_cols = df.columns.tolist()
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        chart_type = st.selectbox("Chart type", ["Bar", "Line", "Area"], index=0)
                    with col_b:
                        x_col = st.selectbox("X axis", options=all_cols)
                    with col_c:
                        # Warn if there are no numeric columns for Y axis
                        if not num_cols:
                            st.warning("No numeric columns available for Y axis.")
                            y_col = st.selectbox("Y axis", options=all_cols, disabled=True)
                        else:
                            y_col = st.selectbox("Y axis", options=num_cols)

                    if num_cols:
                        if chart_type == "Bar":
                            st.bar_chart(data=df, x=x_col, y=y_col, use_container_width=True)
                        elif chart_type == "Line":
                            st.line_chart(data=df, x=x_col, y=y_col, use_container_width=True)
                        else:
                            st.area_chart(data=df, x=x_col, y=y_col, use_container_width=True)

    # Pinned preview moved to separate tab

    if pin_clicked:
        if not sql_text:
            st.warning("No SQL to pin.")
        else:
            preview = None
            if isinstance(st.session_state.last_result, pd.DataFrame):
                preview = st.session_state.last_result.head(20).to_dict(orient="records")
                preview_cols = st.session_state.last_result.columns.tolist()
            else:
                preview_cols = []
            pin = {
                "id": f"pin_{int(datetime.utcnow().timestamp())}",
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "database": Database,
                "connection_uri": connection_uri,
                "sql": sql_text,
                "question": st.session_state.get("last_user_question", ""),
                "name": (st.session_state.get("pin_name") or st.session_state.get("last_user_question") or ""),
                "preview_columns": preview_cols,
                "preview_rows": preview or [],
            }
            pins = st.session_state.pins
            pins.insert(0, pin)
            st.session_state.pins = pins
            save_pins(pins)
            st.success("Pinned! See 'Saved Pins' tab.")

    if refresh_pins_clicked:
        st.session_state.pins = load_pins()

with tab3:
    st.subheader("Pinned Result")
    selected = None
    if st.session_state.get("selected_pin_id") and st.session_state.get("pins"):
        selected = next((p for p in st.session_state.pins if p["id"] == st.session_state.selected_pin_id), None)
    if not selected:
        st.info("Select a pin from the sidebar to view it here.")
    else:
        st.info(f"Showing pin: {selected.get('name') or selected.get('question') or selected.get('id')}")
        prev_rows = selected.get("preview_rows", [])
        prev_cols = selected.get("preview_columns", [])
        if prev_rows and prev_cols:
            ttab, ctab = st.tabs(["Table", "Chart"])
            with ttab:
                st.dataframe(pd.DataFrame(prev_rows)[prev_cols], use_container_width=True)
            with ctab:
                df_prev = pd.DataFrame(prev_rows)
                all_cols = df_prev.columns.tolist()
                num_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(df_prev[c])]
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    chart_type_s = st.selectbox("Chart type", ["Bar", "Line", "Area"], key="sel_chart_type")
                with col_b:
                    x_col_s = st.selectbox("X axis", options=all_cols, key="sel_x")
                with col_c:
                    y_col_s = st.selectbox("Y axis", options=(num_cols if num_cols else all_cols), key="sel_y")
                if chart_type_s == "Bar":
                    st.bar_chart(data=df_prev, x=x_col_s, y=y_col_s, use_container_width=True)
                elif chart_type_s == "Line":
                    st.line_chart(data=df_prev, x=x_col_s, y=y_col_s, use_container_width=True)
                else:
                    st.area_chart(data=df_prev, x=x_col_s, y=y_col_s, use_container_width=True)
        else:
            st.caption("No preview data stored in this pin. Click Run in sidebar to refresh preview.")
        if st.button("Clear selection"):
            st.session_state.selected_pin_id = None
        else:
            # Actions in main: Show in Runner, Delete
            c1, c2 = st.columns([1,1])
            with c1:
                if st.button("Show in Runner", key="main_pin_to_runner"):
                    st.session_state.generated_sql = selected.get("sql", "")
                    st.success("Loaded into Query Runner.")
            with c2:
                if st.button("Delete", key="main_pin_delete"):
                    st.session_state.pins = [p for p in st.session_state.pins if p["id"] != selected["id"]]
                    save_pins(st.session_state.pins)
                    st.session_state.selected_pin_id = None
                    st.rerun()