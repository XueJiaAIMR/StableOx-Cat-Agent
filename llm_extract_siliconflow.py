import json
from typing import Optional, List, Literal
from pydantic import BaseModel
from siliconflow_llm import SiliconFlow
import re

Action = Literal[
    "list_stable",
    "thermodynamic_stable",
    "summarize_elements",
    "filter_by_elements",
    "analyze_experiment_excel",
    "count_metal_oxides",
    "is_thermo_stable", 
   
]

# llm_extract_siliconflow.py

ACTION_ALLOWED_KEYS = {
    "count_metal_oxides": {"action"},
    # ✅ add elements_include
    "list_stable": {"action", "pH", "v0", "v1", "page", "elements_include", "element_group", "formula", "formulas"},
    "thermodynamic_stable": {"action", "ehull_threshold"},
    "filter_by_elements": {"action", "elements_include", "element_group", "ehull_threshold"},
    "summarize_elements": {"action", "top_n"},
    "analyze_experiment_excel": {"action"},
    "is_thermo_stable": {"action", "formula", "formulas", "ehull_threshold"},
}


class QueryParams(BaseModel):
    action: Action = "list_stable"

    # electrochemical condition
    pH: Optional[int | float] = None
    v0: Optional[float] = None
    v1: Optional[float] = None
    page: Optional[int] = None

    # thermodynamic
    ehull_threshold: Optional[float] = None

    # filtering / statistics
    elements_include: Optional[List[str]] = None
    element_group: Optional[str] = None
    top_n: Optional[int] = None
    
    # show_formula_full / is_thermo_stable / is_echem_stable
    formula: Optional[str] = None
    formulas: Optional[List[str]] = None

llm = SiliconFlow()


def _extract_json(text: str) -> dict: 
    start = text.find("{") 
    if start == -1: 
        raise ValueError(f"Model did not return JSON:\n{text}") 
    decoder = json.JSONDecoder() 
    obj, _ = decoder.raw_decode(text[start:]) 
    if not isinstance(obj, dict): 
        raise ValueError(f"Returned JSON is not an object:\n{text}") 
    return obj


def extract_params(user_text: str) -> QueryParams:
    prompt = f"""
You are a STRICT JSON router+extractor for a metal-oxide stability agent.

Return ONLY one JSON object.
No markdown.
No explanations.
No extra text.

-------------------------------------------------
GLOBAL OUTPUT RULES (HARD)
-------------------------------------------------
- Output exactly ONE valid JSON object.
- NEVER output null.
- NEVER output undefined keys.
- Only include keys allowed for the selected action.
- If a key is REQUIRED for an action, you MUST output it.
- If a field becomes empty after validation, OMIT it.

-------------------------------------------------
AVAILABLE ACTIONS
-------------------------------------------------

1) action="list_stable"
   Electrochemical / aqueous stability.
   REQUIRED: action, pH, v0, v1
   OPTIONAL: page, elements_include, element_group

2) action="thermodynamic_stable"
   Dataset-level thermodynamic stability filtering.
   OPTIONAL: ehull_threshold (default=0.0), elements_include, element_group

3) action="is_thermo_stable"
   Specific formula stability check.
   REQUIRED: action, formula
   OPTIONAL: ehull_threshold (default=0.0)

4) action="filter_by_elements"
   Pure element filtering (no stability context).
   OPTIONAL: elements_include, element_group, ehull_threshold

5) action="count_metal_oxides"
   Dataset size only. No stability logic.

-------------------------------------------------
PRIORITY ORDER (TOP → BOTTOM)
-------------------------------------------------

0) ELECTROCHEMICAL OVERRIDE (HARD)
If ANY of these tokens appear (case-insensitive):
"ORR", "OER", "HER", "propylene","Pourbaix", "aqueous", "electrochemical", "electrochemistry",
"acidic", "neutral", "alkaline", "basic", "pH", "电化学", "电位"
THEN the query IS electrochemical context:
→ action MUST be "list_stable"
→ MUST output pH, v0, v1 (using the strict window rules)
→ If formula/formulas present, MUST include them
→ MUST NOT choose "is_thermo_stable"

1) ELECTROCHEMICAL + MULTIPLE FORMULAS
If electrochemical context AND multiple specific chemical formulas are present:
→ action="list_stable"
→ MUST include formulas=[...]
→ MUST include pH, v0, v1
→ MUST NOT output elements_include
→ MUST NOT output element_group
→ MUST NOT decompose formulas into elements

2) ELECTROCHEMICAL + SPECIFIC FORMULA
If electrochemical context AND a specific chemical formula is present:
→ action="list_stable"
→ MUST include formula
→ MUST include pH, v0, v1
→ MUST NOT output elements_include
→ MUST NOT output element_group
→ MUST NOT decompose the formula into elements

3) MULTIPLE FORMULAS (NO ELECTROCHEMICAL)
If multiple formulas AND NO electrochemical tokens:
→ action="is_thermo_stable", formulas=[...]

4) SINGLE FORMULA (NO ELECTROCHEMICAL)
If a specific formula AND NO electrochemical tokens:
→ action="is_thermo_stable", formula="..."

5) ELECTROCHEMICAL STABILITY (NO SPECIFIC FORMULA)
If electrochemical tokens appear AND no formula/formulas:
→ action="list_stable"

6) THERMODYNAMIC STABILITY
If thermodynamic words appear WITHOUT electrochemical tokens:
→ action="thermodynamic_stable"

7) PURE DATASET SIZE
If only dataset size:
→ action="count_metal_oxides"


ELECTROCHEMICAL PARAMETER RULES (STRICT)
-------------------------------------------------

For action="list_stable":
pH, v0, v1 are REQUIRED.

pH mapping (MUST apply exactly):

- If "acidic" appears → pH = 0
- If "neutral" appears → pH = 7
- If "alkaline" OR "basic" appears → pH = 14

NEVER default to pH=7 unless the word "neutral" appears.

Reaction voltage windows (MUST match exactly):

- ORR → v0=0.6, v1=1.0
- OER → v0=1.23, v1=2.0
- HER → v0=-0.8, v1=0.0
- propylene → v0=2.0, v1=2.0


If ORR/OER/HER appears:
- MUST output both v0 and v1
- MUST use the correct pair
- NEVER mix windows

If explicit voltages are given:
- Use user values.
If two voltages are given:
- Sort: v0=min, v1=max

-------------------------------------------------
THERMODYNAMIC RULE
-------------------------------------------------

If user provides Ehull threshold:
→ extract as ehull_threshold (float)

If not provided:
→ ehull_threshold = 0.0

-------------------------------------------------
ELEMENT RULES (STRICT SCHEMA)
-------------------------------------------------

element_group:
Allowed values ONLY:
"alkali"
"alkaline_earth"
"noble"
"non_noble"

elements_include:
- MUST be an array of valid element symbols
- Each symbol MUST match regex: ^[A-Z][a-z]?$
- Examples: Li, Na, Ru, Sb, W
- MUST NOT contain:
  alkali, alkaline_earth, noble, non_noble

-------------------------------------------------
GROUP HANDLING RULE (HARD)
-------------------------------------------------

If user mentions ONLY a group (e.g. "alkali metal(s)", "noble metals")
and does NOT explicitly mention element symbols,
THEN:
- Output ONLY element_group
- MUST OMIT elements_include

If user mentions BOTH:
(e.g. "alkali and Li")
THEN:
- element_group="alkali"
- elements_include=["Li"]

If a specific formula is given:
→ DO NOT infer element_group automatically.
→ Only output element_group if explicitly mentioned.


NEVER guess representative elements.
NEVER add Li for alkali.
NEVER add Au for noble.
NEVER add Fe for non-noble.

-------------------------------------------------
ELEMENT CONTEXT RULE (STRICT)
-------------------------------------------------

If query explicitly contains words:
"contain", "containing", "with", "including"
AND standalone element symbols
AND NO specific chemical formula,
THEN:

- If electrochemical context → action="list_stable" + element constraints
- If thermodynamic context → action="thermodynamic_stable" + element constraints
- Else → action="filter_by_elements"

If a specific chemical formula is present:
→ NEVER output elements_include automatically
→ NEVER output element_group automatically


-------------------------------------------------
KEY NORMALIZATION
-------------------------------------------------

- pH / PH / ph → pH
- Ignore unit "V"
- Extract element symbols exactly as typed

-------------------------------------------------
STRICT EXAMPLES
-------------------------------------------------

User: "Stable metal oxides containing alkali metal under acidic ORR condition"
Output:
{{"action":"list_stable","pH":0,"v0":0.6,"v1":1.0,"element_group":"alkali"}}

User: "Stable metal oxides containing Li under acidic ORR condition"
Output:
{{"action":"list_stable","pH":0,"v0":0.6,"v1":1.0,"elements_include":["Li"]}}

User: "Stable metal oxides containing alkali and Li under acidic ORR condition"
Output:
{{"action":"list_stable","pH":0,"v0":0.6,"v1":1.0,"element_group":"alkali","elements_include":["Li"]}}

User: "thermodynamically stable oxides containing Sb, Ehull<0.02"
Output:
{{"action":"thermodynamic_stable","ehull_threshold":0.02,"elements_include":["Sb"]}}

User: "materials containing Sb and W"
Output:
{{"action":"filter_by_elements","elements_include":["Sb","W"]}}

User message:
{user_text}
""".strip()


    raw = llm._call(prompt)
    data = _extract_json(raw)

    # 🔥 修复 multi-formula 被放进 formula 的情况
    t = (user_text or "").lower()
    if "formula" in data and isinstance(data["formula"], list):
        data["formulas"] = data["formula"]
        del data["formula"]
    # 只要用户文本出现电化学关键词，就强制走 list_stable
    electro_hit = any(k in t for k in [
                "orr", "oer", "her", "acidic", "alkaline", "basic", "neutral",
                "pourbaix", "electrochemical", "electrochemistry", "ph",
                "电化学", "电位", "酸性", "碱性", "中性"
                ])
    if electro_hit:
        data["action"] = "list_stable"

    # 防止模型乱给 top_n=None（虽然 prompt 要求 omit，但加保险）
    if "top_n" in data and data["top_n"] is None:
        data.pop("top_n")
    # --- 修复 page="" / page=null ---
    if "page" in data:
        if data["page"] in ("", None):
            data.pop("page")
        else:
            try:
                data["page"] = int(data["page"])
            except Exception:
                data.pop("page")

    # 如果模型给了 top_n 但不是 int，尽量矫正
    if "top_n" in data:
        try:
            data["top_n"] = int(data["top_n"])
        except Exception:
            data.pop("top_n")

        
    action = data.get("action", "list_stable")
    allowed = ACTION_ALLOWED_KEYS.get(action)

    if allowed:
        data = {k: v for k, v in data.items() if k in allowed and v is not None}



    return QueryParams(**data)
