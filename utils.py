import re
from typing import Tuple, Dict, Set
from langchain.text_splitter import RecursiveCharacterTextSplitter


def contains_forbidden_statements(sql_query: str) -> bool:
    return bool(re.search(r"\b(DELETE|TRUNCATE|DROP|ALTER|UPDATE|INSERT)\b", sql_query, re.IGNORECASE))


def clean_sql_output(sql_query: str) -> str:
    sql_query = sql_query.replace("<s>", "").replace("</s>", "").strip()
    sql_query = re.sub(r"```sql|```", "", sql_query).strip()
    # Keep only the first SQL statement starting with WITH or SELECT up to the last semicolon in that statement
    m = re.search(r"(?is)\b(WITH|SELECT)\b[\s\S]*?;", sql_query + ";")
    if m:
        return m.group(0).strip().rstrip(";")
    return sql_query


def parse_schema_tables_and_columns(schema_text: str) -> Dict[str, Set[str]]:
    tables: Dict[str, Set[str]] = {}
    current_table = None
    for line in schema_text.split('\n'):
        line = line.strip()
        if line.startswith('Table:'):
            current_table = line.replace('Table:', '').strip()
            tables[current_table.lower()] = set()
        elif current_table and line.startswith('- ') and ':' in line:
            col_part = line[2:].split(':', 1)[0].strip()
            if col_part and col_part.lower() not in ['columns', 'relationship', 'relationships']:
                tables[current_table.lower()].add(col_part)
    return tables


def extract_sql_tables_and_columns(sql_query: str) -> Tuple[Set[str], Set[Tuple[str, str]]]:
    tables: Set[str] = set()
    for match in re.finditer(r'\bFROM\s+(\w+)|JOIN\s+(\w+)', sql_query, re.IGNORECASE):
        table1, table2 = match.groups()
        if table1:
            tables.add(table1.lower())
        if table2:
            tables.add(table2.lower())

    qualified_cols: Set[Tuple[str, str]] = set()
    for match in re.finditer(r'\b([A-Za-z_][\w]*)\.([A-Za-z_][\w]*)', sql_query):
        table, col = match.groups()
        qualified_cols.add((table.lower(), col))
    return tables, qualified_cols


def validate_sql_against_schema(sql_query: str, schema_text: str) -> Tuple[bool, str]:
    if not sql_query or not schema_text:
        return True, ""
    try:
        schema_tables = parse_schema_tables_and_columns(schema_text)
        sql_tables, qualified_cols = extract_sql_tables_and_columns(sql_query)
        missing_tables = sql_tables - set(schema_tables.keys())
        if missing_tables:
            return False, f"Tables not found in schema: {', '.join(sorted(missing_tables))}"
        invalid_cols = []
        for table, col in qualified_cols:
            if table in schema_tables and col not in schema_tables[table]:
                invalid_cols.append(f"{table}.{col}")
        if invalid_cols:
            return False, f"Columns not found in schema: {', '.join(sorted(invalid_cols))}"
        return True, ""
    except Exception as e:
        return True, f"Validation error: {str(e)}"


def _closest(target: str, candidates: list[str]) -> str | None:
    try:
        import difflib
        match = difflib.get_close_matches(target, candidates, n=1, cutoff=0.6)
        return match[0] if match else None
    except Exception:
        return None


def build_schema_lookup(schema_text: str) -> Dict[str, Set[str]]:
    try:
        return parse_schema_tables_and_columns(schema_text)
    except Exception:
        return {}


def suggest_name_corrections(sql_query: str, schema_text: str) -> dict:
    suggestions = {"table_renames": {}, "column_renames": {}}
    if not sql_query or not schema_text:
        return suggestions
    schema_tables = build_schema_lookup(schema_text)
    all_tables = list(schema_tables.keys())
    sql_tables, qualified_cols = extract_sql_tables_and_columns(sql_query)
    for t in sql_tables:
        if t not in schema_tables:
            close = _closest(t, all_tables)
            if close and close != t:
                suggestions["table_renames"][t] = close
    for t, col in qualified_cols:
        if t in schema_tables and col not in schema_tables[t]:
            close = _closest(col, list(schema_tables[t]))
            if close and close != col:
                suggestions["column_renames"][(t, col)] = close
    return suggestions


def apply_name_corrections(sql_query: str, suggestions: dict) -> str:
    if not suggestions:
        return sql_query
    corrected = sql_query
    for (t, wrong_col), right_col in suggestions.get("column_renames", {}).items():
        pattern = rf"\b{re.escape(t)}\.{re.escape(wrong_col)}\b"
        corrected = re.sub(pattern, f"{t}.{right_col}", corrected, flags=re.IGNORECASE)
    for wrong_table, right_table in suggestions.get("table_renames", {}).items():
        corrected = re.sub(rf"(\bFROM\s+)\b{re.escape(wrong_table)}\b", rf"\1{right_table}", corrected, flags=re.IGNORECASE)
        corrected = re.sub(rf"(\bJOIN\s+)\b{re.escape(wrong_table)}\b", rf"\1{right_table}", corrected, flags=re.IGNORECASE)
    return corrected


# ---------------------------------------
# Schema relationship parsing (FK hints)
# ---------------------------------------
def parse_schema_relationships(schema_text: str) -> Dict[str, Set[Tuple[str, str]]]:
    """Parse FK-style relationships from the schema free text.
    Returns mapping: table_lower -> set of (from_col, target_table.col)
    Example line formats supported:
      - "Applicables.ChartererId(FK) references  Charterers.ChartererId(PK)."
      - "Vessels.OwnerId (FK) references Owners.OwnerId (PK)."
      - "Assets.AssetTypeId (FK) references AssetTypes.Id (PK)."
    """
    rels: Dict[str, Set[Tuple[str, str]]] = {}
    if not schema_text:
        return rels
    # Normalize spaces for easier regex
    text = schema_text.replace("\r", "")
    pattern = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*).*?references\s+([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)",
                         re.IGNORECASE)
    for match in pattern.finditer(text):
        from_table, from_col, to_table, to_col = match.groups()
        key = from_table.lower()
        rels.setdefault(key, set()).add((from_col, f"{to_table}.{to_col}"))
    return rels


def render_join_hints(schema_text: str) -> str:
    """Render FK relationships as human-readable join hints for the prompt."""
    rels = parse_schema_relationships(schema_text)
    if not rels:
        return ""
    lines: list[str] = []
    for t in sorted(rels.keys()):
        for from_col, target in sorted(rels[t]):
            lines.append(f"- {t}.{from_col} -> {target}")
    return "\n".join(lines)


def hybrid_chunk_schema(schema_text: str) -> list[str]:
    """
    Hybrid chunking that combines structural (table-wise) and semantic (recursive) splitting.
    Returns list of clean text chunks.
    """
    if not schema_text.strip():
        return []

    # 1️ Split by table definition first
    table_chunks = re.split(r"(?i)(?=Table\s*:)", schema_text)
    table_chunks = [chunk.strip() for chunk in table_chunks if chunk.strip()]

    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "]
    )

    for t_chunk in table_chunks:
        # 2️ Semantic sub-split for large table definitions
        if len(t_chunk) > 1000:
            sub_chunks = text_splitter.split_text(t_chunk)
            all_chunks.extend(sub_chunks)
        else:
            all_chunks.append(t_chunk)

    # 3️ Clean and deduplicate
    seen = set()
    unique_chunks = []
    for chunk in all_chunks:
        c = chunk.strip()
        if c and c not in seen:
            unique_chunks.append(c)
            seen.add(c)

    return unique_chunks


