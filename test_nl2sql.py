import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from main import generate_best_sql

schema_text = """
(Table your full schema here. For brevity, use a minimal version or load from file.)
Table: Cargoes
Columns:
- CargoId: integer (primary key)
- CargoName: varchar
- CreatedDate: datetime (nullable)
- UpdatedDate: datetime (nullable)
- DeletedDate: datetime (nullable)
- Active: bit

Table: Applicables
Columns:
- ApplicableId: integer (primary key)
- ChartererId: integer (foreign key)
- ApplicableName: nvarchar
- Active: bit

Table: Charterers
Columns:
- ChartererId: integer (primary key)
- ChartererName: nvarchar
- Active: bit

Table: Assets
Columns:
- Name: varchar
- AssetTypeId: integer (foreign key)
- Id: integer (primary key)

Table: AssetTypes
Columns:
- Id: integer (primary key)
- Name: varchar
"""

test_cases = [
    {
        "question": "List all active cargoes.",
        "expected": "SELECT CargoId, CargoName FROM Cargoes WHERE Active = 1;"
    },
    {
        "question": "Get all applicables along with their charterer names.",
        "expected": (
            "SELECT Applicables.ApplicableId, Applicables.ApplicableName, Charterers.ChartererName "
            "FROM Applicables "
            "JOIN Charterers ON Applicables.ChartererId = Charterers.ChartererId;"
        )
    },
    {
        "question": "Find all asset names with their category name.",
        "expected": (
            "SELECT Assets.Name, AssetTypes.Name AS AssetTypeName "
            "FROM Assets "
            "JOIN AssetTypes ON Assets.AssetTypeId = AssetTypes.Id;"
        )
    }
]

def normalize(sql):
    return " ".join(sql.lower().replace("\n", " ").split())

for case in test_cases:
    generated_sql = generate_best_sql(case["question"], "SQL Server", schema_text)
    print(f"Question: {case['question']}")
    print(f"Expected: {case['expected']}")
    print(f"Generated: {generated_sql}")
    if normalize(case["expected"]) in normalize(generated_sql):
        print("✅ PASSED")
    else:
        print("❌ FAILED")
    print("-" * 80)
