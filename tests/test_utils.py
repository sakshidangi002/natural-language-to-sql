import pytest

from utils import (
    parse_schema_tables_and_columns,
    extract_sql_tables_and_columns,
    validate_sql_against_schema,
    suggest_name_corrections,
    apply_name_corrections,
    parse_schema_relationships,
    render_join_hints,
)


SCHEMA = """
Table: Voyages
- VoyageId: int
- VesselVoyageCompletedDate: datetime
- TCCBudgetUSD: decimal
- TCCActual: decimal

Table: Cargoes
- CargoId: int
- CargoName: text

Table: CargoStageDetails
- LoadToCargo: int
- PreviousCargo: int
""".strip()


def test_parse_schema_tables_and_columns():
    tables = parse_schema_tables_and_columns(SCHEMA)
    assert 'voyages' in tables and 'cargoes' in tables
    assert 'VesselVoyageCompletedDate' in tables['voyages']
    assert 'TCCActual' in tables['voyages']


def test_extract_sql_tables_and_columns():
    sql = (
        "SELECT v.TCCActual FROM Voyages v JOIN Cargoes c ON c.CargoId = v.VoyageId"
    )
    tables, qcols = extract_sql_tables_and_columns(sql)
    assert 'voyages' in tables and 'cargoes' in tables
    assert ('v', 'TCCActual') not in qcols  # only fully qualified table names are captured


def test_validate_sql_against_schema_valid():
    sql = (
        "SELECT Voyages.TCCActual FROM Voyages WHERE strftime('%Y', Voyages.VesselVoyageCompletedDate) = '2024'"
    )
    ok, err = validate_sql_against_schema(sql, SCHEMA)
    assert ok and err == ""


def test_validate_sql_against_schema_missing_table():
    sql = "SELECT X.TCCActual FROM X"
    ok, err = validate_sql_against_schema(sql, SCHEMA)
    assert not ok and 'Tables not found' in err


def test_autocorrect_columns():
    bad_sql = "SELECT Voyages.TCCActul FROM Voyages"
    sugg = suggest_name_corrections(bad_sql, SCHEMA)
    fixed = apply_name_corrections(bad_sql, sugg)
    assert 'TCCActual' in fixed


def test_clean_sql_output_and_forbidden():
    from utils import clean_sql_output, contains_forbidden_statements
    raw = "```sql\nSELECT * FROM Voyages; SELECT * FROM Cargoes;\n```"
    cleaned = clean_sql_output(raw)
    assert cleaned.strip().startswith("SELECT") and "```" not in cleaned
    assert cleaned.strip().count("SELECT") == 1
    assert contains_forbidden_statements("DELETE FROM X") is True
    assert contains_forbidden_statements("SELECT * FROM X") is False


def test_autocorrect_then_validate():
    bad_sql = "SELECT Voyages.TCCActul FROM Voyages WHERE strftime('%Y', Voyages.VesselVoyageCompletedDate)='2024'"
    ok, err = validate_sql_against_schema(bad_sql, SCHEMA)
    assert not ok and 'Columns not found' in err
    sugg = suggest_name_corrections(bad_sql, SCHEMA)
    fixed = apply_name_corrections(bad_sql, sugg)
    ok2, err2 = validate_sql_against_schema(fixed, SCHEMA)
    assert ok2 and err2 == ""


def test_parse_relationships_and_hints():
    rels = parse_schema_relationships(SCHEMA + "\nApplicables.ChartererId(FK) references  Charterers.ChartererId(PK).")
    assert 'applicables' in rels
    hints = render_join_hints(SCHEMA + "\nVessels.OwnerId (FK) references Owners.OwnerId (PK).")
    assert 'vessels.OwnerId -> Owners.OwnerId' in hints or 'vessels.ownerid' in hints.lower()


