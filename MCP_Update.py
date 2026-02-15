from typing import Any, Dict, List, Optional, Union
import pandas as pd
import numpy as np
import ast
import math
import re
import logging
import os

from mcp.server.fastmcp import FastMCP

logging.basicConfig(level=logging.INFO)

mcp = FastMCP(
    name="pourbaix-stability",
    host="127.0.0.1",
    port=8001,
)

# ================= 原始逻辑（保留 + 修正 parameter） =================

def parse_float(x: Union[str, float, int]) -> float:
    """Parse numeric input safely."""
    if isinstance(x, (int, float)):
        return float(x)
    if not isinstance(x, str):
        raise ValueError(f"Invalid type for float: {type(x)}")
    s = x.strip()
    if not re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", s):
        raise ValueError(f"Invalid numeric string: {x}")
    return float(s)


def parameter(pH: float, v0: Union[str, float, int], v1: Union[str, float, int]):
    """
    v0, v1: potential vs RHE (用户输入)
    转为 SHE: V(SHE)=V(RHE)-0.059*pH
    然后映射到 [-2,4] step=0.01 的离散网格
    """
    v0 = parse_float(v0)
    v1 = parse_float(v1)

    v0_SHE = round(v0 - pH * 0.059, 2)
    v1_SHE = round(v1 - pH * 0.059, 2)

    # 网格
    V_start, V_end = -2.0, 4.0
    index_rename = [round(x, 2) for x in np.linspace(V_start, V_end, int((V_end - V_start) / 0.01) + 1)]
    grid = np.array(index_rename, dtype=float)

    # 允许用户反向输入（v0>v1）
    if v1_SHE < v0_SHE:
        v0_SHE, v1_SHE = v1_SHE, v0_SHE

    # 将 v0_SHE 映射到网格：取 >= v0_SHE 的第一个点
    if v0_SHE <= V_start:
        v0_real = V_start
    elif v0_SHE >= V_end:
        v0_real = V_end
    else:
        if v0_SHE in index_rename:
            v0_real = float(v0_SHE)
        else:
            v0_real = float(grid[grid > v0_SHE][0])

    # 将 v1_SHE 映射到网格：取 <= v1_SHE 的最后一个点
    # 关键修复：当区间极窄或 v1==v0 时，保证 v1_real 不小于 v0_real
    if abs(v1_SHE - v0_SHE) < 1e-12:
        v1_real = v0_real
    else:
        if v1_SHE <= V_start:
            v1_real = V_start
        elif v1_SHE >= V_end:
            v1_real = V_end
        else:
            if v1_SHE in index_rename:
                v1_real = float(v1_SHE)
            else:
                v1_real = float(grid[grid < v1_SHE][-1])

        if v1_real < v0_real:
            v1_real = v0_real

    return float(v0_real), float(v1_real), index_rename


def dataset(path: str, index_rename: List[float]):
    database = pd.read_pickle(path)
    data_V = database.iloc[:, 3:]
    data_V.columns = index_rename
    return database, data_V


def Gpbx_entry_id_ion(
    i: int,
    database: pd.DataFrame,
    data_V: pd.DataFrame,
    v0_real: float,
    v1_real: float
):
    materials = data_V.iloc[i]
    material_id = database.iloc[i]["material_id"]

    V_num_list = np.linspace(v0_real, v1_real, int(round((v1_real - v0_real) / 0.01, 3)) + 1)

    Gpbx_i, entry_id_i, species_i, ion_num = [], [], [], []
    for v in V_num_list:
        v = round(float(v), 3)
        cell = materials[round(v, 2)]
        if isinstance(cell, str):
            str_all_to_dict = ast.literal_eval(cell)
        else:
            str_all_to_dict = cell

        Gpbx = str_all_to_dict["Gpbx"]
        entry_id = str(str_all_to_dict["entry_id"])
        species = str_all_to_dict["species"]

        if "ion" in entry_id:
            ion_num.append(1)

        Gpbx_i.append(Gpbx)
        entry_id_i.append(entry_id)
        species_i.append(species)

    return max(Gpbx_i), entry_id_i, species_i, ion_num, V_num_list, material_id


def stable_phase(V_num_list: np.ndarray, species_i: List[str]):
    rst: Dict[str, List[float]] = {}
    for v, s in zip(V_num_list, species_i):
        v = round(float(v), 3)
        rst.setdefault(s, []).append(v)
    rst_new = {k: f"{v[0]}-{v[-1]} V" for k, v in rst.items()}
    return {"stable_species_VS_SHE": str(rst_new)}


# ================= 新增：formula 子集筛选辅助（最小新增） =================

def _normalize_formula(s: str) -> str:
    return str(s).strip()

def _filter_indices_by_formula(database: pd.DataFrame, formula: Union[str, List[str]]) -> List[Any]:
    if isinstance(formula, str):
        formulas = [_normalize_formula(formula)]
    else:
        formulas = [_normalize_formula(x) for x in formula]

    col = "formula_pretty" if "formula_pretty" in database.columns else "pretty_formula"
    if col not in database.columns:
        return []

    series = database[col].astype(str).map(_normalize_formula)
    mask = series.isin(formulas)
    return database.index[mask].tolist()

def Gpbx_entry_id_ion_loc(
    idx: Any,
    database: pd.DataFrame,
    data_V: pd.DataFrame,
    v0_real: float,
    v1_real: float
):
    """同 Gpbx_entry_id_ion，但用 loc，解决筛选后 index 不连续的问题。"""
    materials = data_V.loc[idx]
    material_id = database.loc[idx]["material_id"]

    V_num_list = np.linspace(v0_real, v1_real, int(round((v1_real - v0_real) / 0.01, 3)) + 1)

    Gpbx_i, entry_id_i, species_i, ion_num = [], [], [], []
    for v in V_num_list:
        v = round(float(v), 3)
        cell = materials[round(v, 2)]
        if isinstance(cell, str):
            str_all_to_dict = ast.literal_eval(cell)
        else:
            str_all_to_dict = cell

        Gpbx = str_all_to_dict["Gpbx"]
        entry_id = str(str_all_to_dict["entry_id"])
        species = str_all_to_dict["species"]

        if "ion" in entry_id:
            ion_num.append(1)

        Gpbx_i.append(Gpbx)
        entry_id_i.append(entry_id)
        species_i.append(species)

    return max(Gpbx_i), entry_id_i, species_i, ion_num, V_num_list, material_id


# ================= MCP tools =================

@mcp.tool()
async def analyze_stability(
    pH: float,
    v0: Union[str, float],
    v1: Union[str, float],
    path: Optional[str] = None,
    page: Optional[int] = None,
    page_size: int = 200
) -> Dict[str, Any]:
    if not (1 <= page_size <= 5000):
        return {"error": "page_size must be between 1 and 5000"}

    try:
        v0_real, v1_real, index_rename = parameter(pH, v0, v1)
    except Exception as e:
        return {"error": f"参数解析失败: {e}"}

    path_pkl = path or f"./ph = {int(pH)}.pkl"
    logging.info("CWD=%s", os.getcwd())
    logging.info("Using PKL=%s exists=%s", path_pkl, os.path.exists(path_pkl))
    try:
        database, data_V = dataset(path_pkl, index_rename)
    except Exception as e:
        return {"error": f"无法读取数据库文件: {e}", "path": path_pkl}

    stable_materials: List[Dict[str, Any]] = []

    for i in range(len(database)):
        try:
            Gpbx_i_max, entry_id_i, species_i, ion_num, V_num_list, material_id = \
                Gpbx_entry_id_ion(i, database, data_V, v0_real, v1_real)
        except Exception as e:
            stable_materials.append({
                "material_id": str(database.iloc[i].get("material_id", "")),
                "error": f"该材料解析失败: {e}"
            })
            continue

        if Gpbx_i_max < 0.5:
            row = database.iloc[i]

            base_info = {
                "material_id": row.get("material_id"),
                "ICSD_IDs": row.get("ICSD_IDs"),
                "formula_pretty": row.get("formula_pretty") or row.get("pretty_formula"),
                "max_Gpbx": round(float(Gpbx_i_max), 3),
            }

            phase = stable_phase(V_num_list, species_i)
            result = {**base_info, **phase}

            # === 你的条件逻辑（原封不动）===
            if material_id in str(entry_id_i):
                stable_materials.append(result)
            else:
                if "ion" in str(entry_id_i):
                    if len(V_num_list) > 10:
                        if len(ion_num) <= len(V_num_list) - 1:
                            stable_materials.append(result)
                    elif 1 < len(V_num_list) <= 10:
                        if len(ion_num) <= 1:
                            stable_materials.append(result)
                    else:  # len(V_num_list) <= 1
                        if len(ion_num) == 0:
                            stable_materials.append(result)
                else:
                    stable_materials.append(result)

    logging.info("analyze_stability done. path=%s total=%d", path_pkl, len(stable_materials))

    total = len(stable_materials)
    if total == 0:
        return {"total": 0, "items": []}

    if page is None:
        return {
            "total": total,
            "page": 1,
            "page_size": total,
            "has_more": False,
            "items": stable_materials,
            "message": f"Returned all {total} items in one batch."
        }

    page = max(int(page), 1)
    start = (page - 1) * page_size
    end = start + page_size
    items = stable_materials[start:end]
    has_more = end < total
    total_pages = math.ceil(total / page_size)

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "has_more": has_more,
        "items": items,
        "message": f"Page {page} of {total_pages} retrieved. {max(total - end, 0)} items remaining."
    }


@mcp.tool()
async def analyze_stability_by_formula(
    pH: float,
    v0: Union[str, float],
    v1: Union[str, float],
    formula: Union[str, List[str]],
    path: Optional[str] = None,
    page: Optional[int] = None,
    page_size: int = 200
) -> Dict[str, Any]:
    """和 analyze_stability 相同逻辑，但只跑指定 formula_pretty（支持多行/多晶型）。"""
    if not (1 <= page_size <= 5000):
        return {"error": "page_size must be between 1 and 5000"}

    try:
        v0_real, v1_real, index_rename = parameter(pH, v0, v1)
    except Exception as e:
        return {"error": f"参数解析失败: {e}"}

    path_pkl = path or f"./ph = {int(pH)}.pkl"
    try:
        database, data_V = dataset(path_pkl, index_rename)
    except Exception as e:
        return {"error": f"无法读取数据库文件: {e}", "path": path_pkl}

    idx_list = _filter_indices_by_formula(database, formula)
    if len(idx_list) == 0:
        return {
            "total": 0,
            "items": [],
            "message": "No rows matched the given formula_pretty / pretty_formula."
        }

    stable_materials: List[Dict[str, Any]] = []

    for idx in idx_list:
        try:
            Gpbx_i_max, entry_id_i, species_i, ion_num, V_num_list, material_id = \
                Gpbx_entry_id_ion_loc(idx, database, data_V, v0_real, v1_real)
        except Exception as e:
            row = database.loc[idx]
            stable_materials.append({
                "material_id": str(row.get("material_id", "")),
                "formula_pretty": row.get("formula_pretty") or row.get("pretty_formula"),
                "db_index": str(idx),
                "error": f"该材料解析失败: {e}"
            })
            continue

        if Gpbx_i_max < 0.5:
            row = database.loc[idx]

            base_info = {
                "material_id": row.get("material_id"),
                "ICSD_IDs": row.get("ICSD_IDs"),
                "formula_pretty": row.get("formula_pretty") or row.get("pretty_formula"),
                "max_Gpbx": round(float(Gpbx_i_max), 3),
                "db_index": str(idx),
            }

            phase = stable_phase(V_num_list, species_i)
            result = {**base_info, **phase}

            # === 你的条件逻辑（原封不动）===
            if material_id in str(entry_id_i):
                stable_materials.append(result)
            else:
                if "ion" in str(entry_id_i):
                    if len(V_num_list) > 10:
                        if len(ion_num) <= len(V_num_list) - 1:
                            stable_materials.append(result)
                    elif 1 < len(V_num_list) <= 10:
                        if len(ion_num) <= 1:
                            stable_materials.append(result)
                    else:  # len(V_num_list) <= 1
                        if len(ion_num) == 0:
                            stable_materials.append(result)
                else:
                    stable_materials.append(result)

    total = len(stable_materials)
    if page is None:
        return {
            "total": total,
            "page": 1,
            "page_size": total,
            "has_more": False,
            "items": stable_materials,
            "message": f"Returned all {total} items in one batch."
        }

    page = max(int(page), 1)
    start = (page - 1) * page_size
    end = start + page_size
    items = stable_materials[start:end]
    has_more = end < total
    total_pages = math.ceil(total / page_size)

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "has_more": has_more,
        "items": items,
        "message": f"Page {page} of {total_pages} retrieved. {max(total - end, 0)} items remaining."
    }


if __name__ == "__main__":
    # 你现在用 streamable-http 是可以的（用于 HTTP client 调用）
    mcp.run(transport="streamable-http")
